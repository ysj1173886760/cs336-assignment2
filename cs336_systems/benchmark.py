from copy import deepcopy
import statistics
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
import timeit
import math
import torch
import time
from functools import wraps
from contextlib import nullcontext
import matplotlib.pyplot as plt


VOCAB_SIZE = 10000
BATCH_SIZE = 4
ROPE_THETA = 10000.0
DEVICE = "cuda"

small_model_config = {
  "d_model": 768,
  "d_ff": 3072,
  "num_layers": 12,
  "num_heads": 12,
  "context_length": 1024,
  "name": "small"
}
medium_model_config = {
  "d_model": 1024,
  "d_ff": 4096,
  "num_layers": 24,
  "num_heads": 16,
  "context_length": 1024,
  "name": "medium"
}
large_model_config = {
  "d_model": 1280,
  "d_ff": 5120,
  "num_layers": 36,
  "num_heads": 20,
  "context_length": 1024,
  "name": "large"
}
xl_model_config = {
  "d_model": 1600,
  "d_ff": 6400,
  "num_layers": 48,
  "num_heads": 25,
  "context_length": 1024,
  "name": "xl"
}
b2_7_b_model_config = {
  "d_model": 2560,
  "d_ff": 10240,
  "num_layers": 32,
  "num_heads": 32,
  "context_length": 1024,
  "name": "2.7b"
}

model_list = [
  small_model_config,
  medium_model_config,
  large_model_config,
]


def build_lm(d_model, d_ff, num_layers, num_heads, context_length, name):
  lm = BasicsTransformerLM(VOCAB_SIZE, context_length, d_model, num_layers, num_heads, d_ff, ROPE_THETA)
  # lm = torch.compile(lm)
  lm = lm.to(DEVICE)
  return lm

def timeit_perf(sync_cuda=False, verbose=False):
    """
    Wrapper to time any function using time.perf_counter()
    sync_cuda=True 时会在前后加 torch.cuda.synchronize()
    """
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if sync_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            if sync_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if verbose:
                print(f"[{fn.__name__}] took {elapsed*1000:.3f} ms")
            # return in ms
            return elapsed*1000
        return wrapper
    return decorator

def benchmark_fn(func, func_name, warmup_iteration=5, benchmark_iteration=10, should_print=True):
  for i in range(warmup_iteration):
    func()
  
  # times = timeit.repeat(func, number=1, repeat=benchmark_iteration)
  # use ms to measure the time
  times = [func() for _ in range(benchmark_iteration)]

  avg = statistics.mean(times)
  std = statistics.stdev(times)
  median = statistics.median(times)
  max_time = max(times)

  if should_print:
    print(f"Benchmark func {func_name}")
    print(f"Mean: {avg:.2f}ms")
    print(f"median: {median:.2f}ms") 
    print(f"std: {std:.2f}ms") 
    print(f"max: {max_time:.2f}ms") 
  return avg

def generate_batch_data(context_length, batch_size=BATCH_SIZE, device=DEVICE):
  x = torch.randint(low=0, high=VOCAB_SIZE, size=(batch_size, context_length), device=device, dtype=torch.long)
  return x

@timeit_perf(sync_cuda=True, verbose=False)
def forward_pass(lm, data, context_manager):
  with context_manager:
    lm.forward(data)

@torch.no_grad
def benchmark_forward(lm, context_manager = nullcontext()):
  context_length = lm.context_length
  data = generate_batch_data(context_length)

  func = lambda: forward_pass(lm, data, context_manager)

  return benchmark_fn(func, "forward_pass")

@timeit_perf(sync_cuda=True, verbose=False)
def backward_perf(loss):
  loss.backward()

def backward_pass(lm, x, y, context_manager):
  with context_manager:
    y_pred = lm.forward(x)
    loss = cross_entropy(y_pred, y)

    return backward_perf(loss)


def benchmark_backward(lm, context_manager = nullcontext()):
  context_length = lm.context_length
  data = generate_batch_data(context_length)
  label = generate_batch_data(context_length)

  func = lambda: backward_pass(lm, data, label, context_manager)

  return benchmark_fn(func, "backward_pass")

def benchmark_with_precision():
  results = {"float32": [], "float16": []}
  labels = []


  for model in model_list:
    labels.append(model.get("name", str(model)))

    model = deepcopy(model)
    model["context_length"] = 256

    lm = build_lm(**model)

    f32_fwd = benchmark_forward(lm)
    f32_bwd = benchmark_backward(lm)
    results["float32"].append((f32_fwd, f32_bwd))

    context_manager = torch.autocast(device_type=DEVICE, dtype=torch.float16)
    f16_fwd = benchmark_forward(lm, context_manager)
    f16_bwd = benchmark_backward(lm, context_manager)
    results["float16"].append((f16_fwd, f16_bwd))
  
  plot_benchmark(labels, results)


def plot_benchmark(labels, results):
    """绘制每种精度的 forward/backward 时间柱状图"""
    precisions = list(results.keys())
    n_models = len(labels)

    forward_means = [[results[p][i][0] for i in range(n_models)] for p in precisions]
    backward_means = [[results[p][i][1] for i in range(n_models)] for p in precisions]

    x = range(n_models)
    bar_width = 0.25

    # Forward
    plt.figure(figsize=(8, 4))
    for i, p in enumerate(precisions):
        plt.bar([xx + i * bar_width for xx in x], forward_means[i],
                width=bar_width, label=f"{p} forward")
    plt.xticks([xx + bar_width for xx in x], labels, rotation=15)
    plt.ylabel("Time (ms)")
    plt.title("Forward Benchmark by Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_benchmark_forward.png", dpi=160)
    plt.close()

    # Backward
    plt.figure(figsize=(8, 4))
    for i, p in enumerate(precisions):
        plt.bar([xx + i * bar_width for xx in x], backward_means[i],
                width=bar_width, label=f"{p} backward")
    plt.xticks([xx + bar_width for xx in x], labels, rotation=15)
    plt.ylabel("Time (ms)")
    plt.title("Backward Benchmark by Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_benchmark_backward.png", dpi=160)
    plt.close()

def benchmark_memory():
    torch.cuda.memory._record_memory_history(max_entries=1000000)
    model = deepcopy(small_model_config)
    model["context_length"] = 512
    lm = build_lm(**model)
    context_length = lm.context_length
    data = generate_batch_data(context_length)
    label = generate_batch_data(context_length)
    optimizer = AdamW(
        lm.parameters(),
    )

    # warmup
    # for i in range(3):
    #   y = lm(data)
    #   loss = cross_entropy(y, label)
    #   optimizer.zero_grad()
    #   loss.backward()
    #   optimizer.step()

    with torch.autocast(device_type=DEVICE, dtype=torch.float16):
      for i in range(3):
        y = lm(data)
        loss = cross_entropy(y, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.cuda.memory._dump_snapshot("memory_snapshot_optimizer_512.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
    


if __name__ == "__main__":
  lm = build_lm(**small_model_config)
  
  benchmark_forward(lm)
  benchmark_backward(lm)
  # benchmark_with_precision()
  # benchmark_memory()