"""Bonus: scaled dot-product attention (asked in the Roblox ML coding round).

attention(Q, K, V, mask) = softmax(Q K^T / sqrt(d_k) + mask) V
Q: (n_q, d_k), K: (n_k, d_k), V: (n_k, d_v); mask (optional): (n_q, n_k)
with 0 where allowed and -inf (or a large negative number) where blocked.
Return (output (n_q, d_v), weights (n_q, n_k)).
Use a numerically stable softmax (subtract the row max).

Interview checklist: why scale by sqrt(d_k), causal masks, multi-head
attention (split d_model into heads), O(n^2) memory.
"""
import numpy as np


def scaled_dot_product_attention(Q, K, V, mask=None):
    raise NotImplementedError
