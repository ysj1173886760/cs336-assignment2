from torch import Tensor
from jaxtyping import Float, Bool, Int
from einops import rearrange, einsum
import torch
import math
import triton
import triton.language as tl

# B_q = 16
# B_k = 32
B_q = 32
B_k = 32

class PyTorchFlashAtten(torch.autograd.Function):
  @staticmethod
  def forward(ctx, 
    Q: Float[Tensor, " batch queries d"],
    K: Float[Tensor, " batch keys    d"],
    V: Float[Tensor, " batch keys    d"],
              is_causal=False):
    batch_size, n_q, d = Q.shape
    n_k = K.shape[1]

    t_q = n_q // B_q
    t_k = n_k // B_k

    # initialize O
    # split Q
    Q = rearrange(Q, "... (t_q b_q) d -> ... t_q b_q d", t_q=t_q, b_q=B_q)
    # split k, v
    K = rearrange(K, "... (t_k b_k) d -> ... t_k b_k d", t_k=t_k, b_k=B_k)
    V = rearrange(V, "... (t_k b_k) d -> ... t_k b_k d", t_k=t_k, b_k=B_k)

    L = torch.zeros((batch_size, t_q, B_q, ))
    O = torch.zeros((batch_size, t_q, B_q, d))
    
    for batch_index in range(batch_size):
      for i in range(t_q):
        q_i = Q[batch_index][i]

        o_i = torch.zeros((B_q, d))
        m_i = torch.full((B_q,), float('-inf'))
        l_i = torch.zeros((B_q,))
        for j in range(t_k):
          k_j = K[batch_index][j]
          v_j = V[batch_index][j]

          atten_score = einsum(q_i, k_j, "query d, key d -> query key") / math.sqrt(d)

          row_max, _ = torch.max(atten_score, dim=1)
          new_m = torch.maximum(row_max, m_i)
          p = torch.exp(atten_score - new_m.unsqueeze(1))
          scale_factor = torch.exp(m_i - new_m)
          l_i = scale_factor * l_i + torch.sum(p, dim=1)
          o_i = o_i * scale_factor.unsqueeze(1) + einsum(p, v_j, "query key, key d -> query d")
          m_i = new_m
        # compute final o_i
        o_i = o_i / l_i.unsqueeze(1)
        l_i = m_i + torch.log(l_i)
        # write back
        L[batch_index][i] = l_i
        O[batch_index][i] = o_i

    L = rearrange(L, "... t_q b_q -> ... (t_q b_q)")
    O = rearrange(O, "... t_q b_q d -> ... (t_q b_q) d")

    ctx.save_for_backward(Q, K, V, L, O)

    return O

  @staticmethod
  def backward(ctx, grad_output):
    Q, K, V, L, O = ctx.saved_tensors

    d_O: Tensor[Float, "batch query d"] = grad_output

    batch_size, t_q, b_q, d = Q.shape
    t_k = K.shape[1]

    d_O = rearrange(d_O, "... (t_q b_q) d -> ... t_q b_q d", t_q=t_q, b_q=B_q)
    O = rearrange(O, "... (t_q b_q) d -> ... t_q b_q d", t_q=t_q, b_q=B_q)
    L = rearrange(L, "... (t_q b_q) -> ... t_q b_q", t_q=t_q, b_q=B_q)

    d_q = torch.zeros((batch_size, t_q, B_q, d))
    d_k = torch.zeros((batch_size, t_k, B_k, d))
    d_v = torch.zeros((batch_size, t_k, B_k, d))

    for batch_index in range(batch_size):
      for j in range(t_k):
        d_k_j = torch.zeros((B_k, d))
        d_v_j = torch.zeros((B_k, d))
        k_j = K[batch_index][j]
        v_j = V[batch_index][j]

        for i in range(t_q):
          q_i = Q[batch_index][i]
          l_i = L[batch_index][i]
          d_O_i = d_O[batch_index][i]
          O_i = O[batch_index][i]

          s_i = einsum(q_i, k_j, "query d, key d -> query key") / math.sqrt(d)
          p: Tensor[Float, "B_q, B_k"] = torch.exp(s_i - l_i.unsqueeze(1))

          d_v_j = d_v_j + einsum(p, d_O_i, "B_q B_k, B_q d -> B_k d")
          d_p = einsum(d_O_i, v_j, "B_q d, B_k d -> B_q B_k")
          D_i = torch.sum(d_O_i * O_i, dim=1).unsqueeze(1)
          d_s_i = p * (d_p - D_i)
          d_k_j = d_k_j + einsum(d_s_i, q_i, "B_q B_k, B_q d -> B_k d") / math.sqrt(d)
          d_q_i = einsum(d_s_i, k_j, " B_q B_k, B_k d -> B_q d") / math.sqrt(d)
          d_q[batch_index][i] = d_q[batch_index][i] + d_q_i

        d_k[batch_index][j] = d_k[batch_index][j] + d_k_j
        d_v[batch_index][j] = d_v[batch_index][j] + d_v_j
    
    d_q = rearrange(d_q, "... t_q B_q d -> ... (t_q B_q) d")
    d_k = rearrange(d_k, "... t_k B_k d -> ... (t_k B_k) d")
    d_v = rearrange(d_v, "... t_k B_k d -> ... (t_k B_k) d")
    return d_q, d_k, d_v, None

@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,          # [B, N_q, D], [B, N_k, D], [B, N_k, D]
    O_ptr, L_ptr,                 # [B, N_q, D], [B, N_q]
    stride_q_b, stride_q_n, stride_q_d,
    stride_k_b, stride_k_n, stride_k_d,
    stride_v_b, stride_v_n, stride_v_d,
    stride_o_b, stride_o_n, stride_o_d,
    stride_l_b, stride_l_n,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    # Offset each pointer with the corresponding batch index # multiplied with the batch stride for each tensor 
    Q_block_ptr = tl.make_block_ptr(
      Q_ptr + batch_index * stride_q_b, 
      shape=(N_QUERIES, D), 
      strides=(stride_q_n, stride_q_d), 
      offsets=(query_tile_index * Q_TILE_SIZE, 0), 
      block_shape=(Q_TILE_SIZE, D),
      order=(0, 1))
    Q = tl.load(Q_block_ptr)
    
    t_k = N_KEYS // K_TILE_SIZE
    m_i = tl.full((Q_TILE_SIZE, ), float('-inf'), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE, ), dtype=tl.float32)
    o_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

    K_block_ptr = tl.make_block_ptr(
      K_ptr + batch_index * stride_k_b,
      shape=(N_KEYS, D),
      strides=(stride_k_n, stride_k_d),
      offsets=(0, 0),
      block_shape=(K_TILE_SIZE, D),
      order=(0, 1)
    )
    V_block_ptr = tl.make_block_ptr(
      V_ptr + batch_index * stride_v_b,
      shape=(N_KEYS, D),
      strides=(stride_v_n, stride_v_d),
      offsets=(0, 0),
      block_shape=(K_TILE_SIZE, D),
      order=(0, 1)
    )
    for j in range(t_k):
      K = tl.load(K_block_ptr)
      V = tl.load(V_block_ptr)
      atten_score = tl.dot(Q, tl.trans(K), allow_tf32=False) * scale

      if is_causal:
        offset_q = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
        offset_k = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        mask = offset_q[:, None] >= offset_k[None, :]
        atten_score = atten_score + tl.where(mask, 0, float('-1e6'))

      row_max = tl.max(atten_score, axis=1)
      new_m = tl.maximum(row_max, m_i)

      p = tl.exp(atten_score - new_m[:, None])
      diff = m_i - new_m
      scale_factor = tl.exp(diff)
      sum_p = tl.sum(p, axis=1)
      tl.static_assert(scale_factor.shape == l_i.shape, "shape mismatch")
      l_i_scaled = scale_factor * l_i
      l_i_scaled_sumed = l_i_scaled + sum_p
      l_i = l_i_scaled_sumed
      p = p.to(V_block_ptr.type.element_ty)
      o_i_scaled = o_i * scale_factor[:, None]
      o_i_sumed = o_i_scaled + tl.dot(p, V, allow_tf32=False)
      o_i = o_i_sumed

      tl.static_assert(m_i.shape == new_m.shape, "shape mismatch")
      tl.static_assert(m_i.dtype == new_m.dtype, "dtype mismatch")
      m_i = new_m

      K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
      V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
      # K_block_ptr = tl.make_block_ptr(
      #   K_ptr + batch_index * stride_k_b,
      #   shape=(N_KEYS, D),
      #   strides=(stride_k_n, stride_k_d),
      #   offsets=(j * K_TILE_SIZE, 0),
      #   block_shape=(K_TILE_SIZE, D),
      #   order=(0, 1)
      # )
      # V_block_ptr = tl.make_block_ptr(
      #   V_ptr + batch_index * stride_v_b,
      #   shape=(N_KEYS, D),
      #   strides=(stride_v_n, stride_v_d),
      #   offsets=(j * K_TILE_SIZE, 0),
      #   block_shape=(K_TILE_SIZE, D),
      #   order=(0, 1)
      # )
    
    o_i = o_i / l_i[:, None]
    l_i = m_i + tl.log(l_i)

    O_block_ptr = tl.make_block_ptr(
      O_ptr + batch_index * stride_o_b,
      shape=(N_QUERIES, D),
      strides=(stride_o_n, stride_o_d),
      offsets=(query_tile_index * Q_TILE_SIZE, 0),
      block_shape=(Q_TILE_SIZE, D),
      order=(0, 1)
    )

    # L_block_ptr = tl.make_block_ptr(
    #   L_ptr + batch_index * stride_l_b,
    #   shape=(N_QUERIES, ),
    #   strides=(stride_l_n, ),
    #   offsets=(query_tile_index * Q_TILE_SIZE, ),
    #   block_shape=(Q_TILE_SIZE, ),
    #   order=(0, )
    # )
    l_offset = batch_index * stride_l_b + query_tile_index * Q_TILE_SIZE
    l_indices = l_offset + tl.arange(0, Q_TILE_SIZE) * stride_l_n
    tl.store(O_block_ptr, o_i)
    tl.store(L_ptr + l_indices, l_i)

class TritonFlashAtten(torch.autograd.Function):
  @staticmethod
  def forward(ctx, 
    Q: Float[Tensor, " batch queries d"],
    K: Float[Tensor, " batch keys    d"],
    V: Float[Tensor, " batch keys    d"],
              is_causal=False):
    batch_size, n_q, d = Q.shape
    n_k = K.shape[1]
    O = torch.empty_like(Q, device=Q.device)
    L = torch.empty(batch_size, n_q, device=Q.device)

    t_q = n_q // B_q
    grid = (t_q, batch_size)
    scale_d = 1.0 / math.sqrt(d)
    flash_attn_fwd_kernel[grid](
      Q, K, V,
      O, L,
      Q.stride(0), Q.stride(1), Q.stride(2),
      K.stride(0), K.stride(1), K.stride(2),
      V.stride(0), V.stride(1), V.stride(2),
      O.stride(0), O.stride(1), O.stride(2),
      L.stride(0), L.stride(1),
      n_q, n_k,
      scale=scale_d, D=d, Q_TILE_SIZE=B_q, K_TILE_SIZE=B_k,
      is_causal=is_causal,
      num_stages=1
    )

    ctx.save_for_backward(Q, K, V, L, O)
    return O

  @staticmethod
  def backward(ctx, grad_output):
    pass
