import torch
import torch.nn as nn
from cs336_basics.model import Linear, scaled_dot_product_attention
from jaxtyping import Float, Bool, Int
from torch import Tensor, atan
from cs336_systems.benchmark import benchmark_fn, timeit_perf
from cs336_systems.flash_attn import TritonFlashAtten

from einops import rearrange, einsum
import einx
import pandas as pd

PRINT_INTETMEDIATE_RESULT = False


class NaiveSelfAttention(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, Q: Float[Tensor, " ... seq d_h"], K: Float[Tensor, " ... seq d_h"], V: Float[Tensor, " ... seq d_h"]) -> Float[Tensor, " ... seq d_h"]:
        """
        Args:
            x: The input to perform multi-headed self-attention on.
            positional_ids: The positional indices along the sequence dimension of the input embeddings.

        Returns:
            Self-attention outputs.
        """
        *b, sequence_length, d_h = Q.size()

        # Construct causal mask
        seq = torch.arange(sequence_length, device=Q.device)
        qi = einx.rearrange('query -> b... query 1', seq, b=[1] * len(b))
        kj = einx.rearrange('key   -> b... 1   key', seq, b=[1] * len(b))
        causal_mask = qi >= kj  # (query, key)

        # Shape: (..., num_heads, sequence_length, d_k)
        return scaled_dot_product_attention(K=K, Q=Q, V=V, mask=causal_mask)

        # Concatenate the attention output from all heads.
        # (..., sequence_length, num_heads * d_v).
        # attn_output = rearrange(attn_output, "batch heads seq d_v -> batch seq (heads d_v)").contiguous()

        # Apply the output projection

@timeit_perf(sync_cuda=True, verbose=False)
def forward_pass(attention, Q, K, V):
  y = attention(Q, K, V)

@timeit_perf(sync_cuda=True, verbose=False)
def backward_only(loss):
    loss.backward(retain_graph=True)

def benchmark_backward(d_h, seq_length):
    device="cuda"
    Q = torch.rand(seq_length, d_h, device=device, requires_grad=True)
    K = torch.rand(seq_length, d_h, device=device, requires_grad=True)
    V = torch.rand(seq_length, d_h, device=device, requires_grad=True)

    attention = NaiveSelfAttention().to(device)
    attention = torch.compile(attention)
    attention = attention.to(device)

    y = attention(Q, K, V)
    loss = y.mean()

    def only_bwd():
        Q.grad = K.grad = V.grad = None
        return backward_only(loss)

    torch.cuda.reset_peak_memory_stats(device)
    backward_time = benchmark_fn(only_bwd, "backward", warmup_iteration=5, benchmark_iteration=100, should_print=PRINT_INTETMEDIATE_RESULT)
    backward_allocated = torch.cuda.memory_allocated(device) / 1024**2
    backward_reserved  = torch.cuda.memory_reserved(device)  / 1024**2
    backward_peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2

    return {
        "backward_time": backward_time,
        "backward_mem_alloc(MB)": backward_allocated,
        "backward_mem_reserved(MB)": backward_reserved,
        "backward_peak_alloc(MB)": backward_peak_alloc,
    }


def benchmark_forward(d_h, seq_length):
  device="cuda"

  Q = torch.rand(seq_length, d_h, device=device)
  K = torch.rand(seq_length, d_h, device=device)
  V = torch.rand(seq_length, d_h, device=device)

  attention = NaiveSelfAttention()
  attention = torch.compile(attention)
  attention = attention.to(device)

  def forward():
    return forward_pass(attention, Q, K, V)
  
  
  with torch.no_grad():
    torch.cuda.reset_peak_memory_stats(device)
    time = benchmark_fn(forward, "forward", warmup_iteration=5, benchmark_iteration=100, should_print=PRINT_INTETMEDIATE_RESULT)
    forward_allocated = torch.cuda.memory_allocated(device) / 1024**2
    forward_reserved  = torch.cuda.memory_reserved(device)  / 1024**2
    forward_peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2


  return {
      "forward_time": time,
      "forward_mem_alloc(MB)": forward_allocated,
      "forward_mem_reserved(MB)": forward_reserved,
      "forward_peak_alloc(MB)": forward_peak_alloc,
  }

def benchmark_attention(d_h, seq_length, run_backward=True):
  try:
    forward_result = benchmark_forward(d_h, seq_length)
    if run_backward:
      backward_result = benchmark_backward(d_h, seq_length)
    else:
      backward_result = {
          "backward_time": None,
          "backward_mem_alloc(MB)": None,
          "backward_mem_reserved(MB)": None,
          "backward_peak_alloc(MB)": None,
      }
    
    # 合并forward和backward的结果
    result = {**forward_result, **backward_result}
    result['d_h'] = d_h
    result['seq_length'] = seq_length
    
    return result
  except Exception as e:
    print(f"Error benchmarking d_h={d_h}, seq_length={seq_length}: {e}")
    # 返回一个包含基本信息但性能数据为None的结果
    return {
        'd_h': d_h,
        'seq_length': seq_length,
        'forward_time': None,
        'forward_mem_alloc(MB)': None,
        'forward_mem_reserved(MB)': None,
        'forward_peak_alloc(MB)': None,
        'backward_time': None,
        'backward_mem_alloc(MB)': None,
        'backward_mem_reserved(MB)': None,
        'backward_peak_alloc(MB)': None,
    }

def benchmark_naive_atten():
    d_h_list = [16, 32, 64, 128]
    seq_length_list = [256, 1024, 4096, 8192, 16384]
    # seq_length_list = [256]

    results = []

    for d_h in d_h_list:
      for seq_length in seq_length_list:
        print(f"Benchmarking d_h={d_h}, seq_length={seq_length}...")
        result = benchmark_attention(d_h, seq_length)
        results.append(result)

    # 创建DataFrame并格式化输出
    df = pd.DataFrame(results)
    
    # 重新排列列的顺序，使参数在前面
    column_order = ['d_h', 'seq_length', 'forward_time', 'forward_mem_alloc(MB)', 
                    'forward_mem_reserved(MB)', 'forward_peak_alloc(MB)',
                    'backward_time', 'backward_mem_alloc(MB)', 
                    'backward_mem_reserved(MB)', 'backward_peak_alloc(MB)']
    df = df[column_order]
    
    # 输出为markdown格式
    print("\n" + "="*80)
    print("Attention Benchmark Results")
    print("="*80 + "\n")
    print(df.to_markdown(index=False, floatfmt=".4f"))
    
    # 也可以保存到文件
    with open('attention_benchmark_results.md', 'w') as f:
      f.write("# Attention Benchmark Results\n\n")
      f.write(df.to_markdown(index=False, floatfmt=".4f"))
    print("\n结果已保存到 attention_benchmark_results.md")


@timeit_perf(sync_cuda=True, verbose=False)
def forward_pass_flash(attention, Q, K, V):
  y = attention(Q, K, V, False)

def benchmark_forward_flash(d_h, seq_length):
  device="cuda"

  Q = torch.rand(1, seq_length, d_h, device=device)
  K = torch.rand(1, seq_length, d_h, device=device)
  V = torch.rand(1, seq_length, d_h, device=device)

  attention = TritonFlashAtten().apply

  def forward():
    return forward_pass_flash(attention, Q, K, V)
  
  with torch.no_grad():
    torch.cuda.reset_peak_memory_stats(device)
    time = benchmark_fn(forward, "forward", warmup_iteration=5, benchmark_iteration=100, should_print=PRINT_INTETMEDIATE_RESULT)
    forward_allocated = torch.cuda.memory_allocated(device) / 1024**2
    forward_reserved  = torch.cuda.memory_reserved(device)  / 1024**2
    forward_peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2

  return {
      "forward_time": time,
      "forward_mem_alloc(MB)": forward_allocated,
      "forward_mem_reserved(MB)": forward_reserved,
      "forward_peak_alloc(MB)": forward_peak_alloc,
  }

def do_benchmark_attention_flash(d_h, seq_length):
  # try:
    forward_result = benchmark_forward_flash(d_h, seq_length)
    backward_result = {
        "backward_time": None,
        "backward_mem_alloc(MB)": None,
        "backward_mem_reserved(MB)": None,
        "backward_peak_alloc(MB)": None,
    }
    # 合并forward和backward的结果
    result = {**forward_result, **backward_result}
    result['d_h'] = d_h
    result['seq_length'] = seq_length
    
    return result
  # except Exception as e:
  #   print(f"Error benchmarking d_h={d_h}, seq_length={seq_length}: {e}")
  #   # 返回一个包含基本信息但性能数据为None的结果
  #   return {
  #       'd_h': d_h,
  #       'seq_length': seq_length,
  #       'forward_time': None,
  #       'forward_mem_alloc(MB)': None,
  #       'forward_mem_reserved(MB)': None,
  #       'forward_peak_alloc(MB)': None,
  #       'backward_time': None,
  #       'backward_mem_alloc(MB)': None,
  #       'backward_mem_reserved(MB)': None,
  #       'backward_peak_alloc(MB)': None,
  #   }

def benchmark_flash_atten():
    d_h_list = [16, 32, 64, 128]
    seq_length_list = [256, 1024, 4096, 8192, 16384]
    # seq_length_list = [256]

    results = []

    for d_h in d_h_list:
      for seq_length in seq_length_list:
        print(f"Benchmarking d_h={d_h}, seq_length={seq_length}...")
        result = do_benchmark_attention_flash(d_h, seq_length)
        results.append(result)

    # 创建DataFrame并格式化输出
    df = pd.DataFrame(results)
    
    # 重新排列列的顺序，使参数在前面
    column_order = ['d_h', 'seq_length', 'forward_time', 'forward_mem_alloc(MB)', 
                    'forward_mem_reserved(MB)', 'forward_peak_alloc(MB)',
                    'backward_time', 'backward_mem_alloc(MB)', 
                    'backward_mem_reserved(MB)', 'backward_peak_alloc(MB)']
    df = df[column_order]
    
    # 输出为markdown格式
    print("\n" + "="*80)
    print("Attention Benchmark Results")
    print("="*80 + "\n")
    print(df.to_markdown(index=False, floatfmt=".4f"))
    
    # 也可以保存到文件
    with open('attention_benchmark_results.md', 'w') as f:
      f.write("# Attention Benchmark Results\n\n")
      f.write(df.to_markdown(index=False, floatfmt=".4f"))
    print("\n结果已保存到 attention_benchmark_results.md")


if __name__ == "__main__":
  # benchmark_naive_atten()
  benchmark_flash_atten()