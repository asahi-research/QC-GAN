##########################################################
# Quaternion Self-Attention Implementation (Fixed Baseline)
# Only change: forward() of QuaternionMultiHeadAttention
##########################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn import Module
import numpy as np
from numpy.random import RandomState
from .quaternion_ops import *
from .quaternion_layers import QuaternionLinear
import math

class QuaternionRMSNorm(nn.Module):
    """Lightweight RMSNorm that normalizes each group of 4 components (r, i, j, k) as a unit."""
    def __init__(self, embed_dim, eps=1e-6):
        super().__init__()
        assert embed_dim % 4 == 0
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(embed_dim // 4))

    def forward(self, x):
        B, L, D = x.shape
        xq = x.view(B, L, -1, 4)
        rms = (xq.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        yq = xq / rms * self.gain.view(1, 1, -1, 1)
        return yq.view(B, L, D)


class QuaternionMultiHeadAttention(Module):
    """
    Quaternion Multi-Head Self-Attention (Tay et al. 2019).
    Fixed: heads processed via batch dimension [B,H,L,D], no Python head loop.
    """

    def __init__(self, embed_dim, num_heads=8, dropout=0.0, bias=True,
                 init_criterion='he', weight_init='quaternion', seed=None,
                 use_rmsnorm=True, rmsnorm_eps=1e-6):
        super(QuaternionMultiHeadAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads

        assert embed_dim % 4 == 0
        assert self.head_dim % 4 == 0

        self.q_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.k_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.v_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.out_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                         init_criterion=init_criterion,
                                         weight_init=weight_init, seed=seed)

        self.dropout_layer = nn.Dropout(dropout)

        self.use_rmsnorm = use_rmsnorm
        if use_rmsnorm:
            self.q_norm = QuaternionRMSNorm(embed_dim, eps=rmsnorm_eps)
            self.k_norm = QuaternionRMSNorm(embed_dim, eps=rmsnorm_eps)

    @staticmethod
    def _hamilton_scores(q, k):
        """
        Hamilton product Q ⊗ K^T → 4 score matrices.
        q, k: [B, H, L, Dh] — all heads batched.
        Returns: list of 4 × [B, H, L, L]
        """
        qr, qi, qj, qk_ = torch.chunk(q, 4, dim=-1)
        kr, ki, kj, kk = torch.chunk(k, 4, dim=-1)

        r = (qr @ kr.transpose(-2, -1) - qi @ ki.transpose(-2, -1)
           - qj @ kj.transpose(-2, -1) - qk_ @ kk.transpose(-2, -1))

        i = (qr @ ki.transpose(-2, -1) + qi @ kr.transpose(-2, -1)
           + qj @ kk.transpose(-2, -1) - qk_ @ kj.transpose(-2, -1))

        j = (qr @ kj.transpose(-2, -1) - qi @ kk.transpose(-2, -1)
           + qj @ kr.transpose(-2, -1) + qk_ @ ki.transpose(-2, -1))

        k = (qr @ kk.transpose(-2, -1) + qi @ kj.transpose(-2, -1)
           - qj @ ki.transpose(-2, -1) + qk_ @ kr.transpose(-2, -1))

        return [r, i, j, k]

    def forward(self, query, key=None, value=None, attn_mask=None, need_weights=False):
        if key is None:
            key = query
        if value is None:
            value = query

        batch_size, seq_len, _ = query.size()

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        if self.use_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # [B, H, L, Dh] — heads in batch dimension
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Hamilton product — all heads in parallel
        scores_list = self._hamilton_scores(q, k)  # 4 × [B, H, L, L]

        # Split V into quaternion components
        vr, vi, vj, vk_ = torch.chunk(v, 4, dim=-1)
        v_components = [vr, vi, vj, vk_]

        scale = math.sqrt(self.head_dim)
        out_components = []
        attn_weights_list = []

        # 4 iterations only (quaternion components — inherent to method)
        for scores, v_comp in zip(scores_list, v_components):
            scores = scores / scale

            if attn_mask is not None:
                while attn_mask.dim() < scores.dim():
                    attn_mask = attn_mask.unsqueeze(0)
                min_val = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(attn_mask == 0, min_val)

            attn = torch.softmax(scores, dim=-1)
            attn = self.dropout_layer(attn)

            if need_weights:
                attn_weights_list.append(attn)

            out_components.append(attn @ v_comp)

        out = torch.cat(out_components, dim=-1)  # [B, H, L, Dh]
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        out = self.out_proj(out)

        if need_weights:
            attn_weights = torch.stack(attn_weights_list).mean(dim=0)
            return out, attn_weights

        return out


class QuaternionSelfAttention(Module):
    """Single-head version — unchanged (it never used a per-head loop)."""

    def __init__(self, embed_dim, dropout=0.0, bias=True,
                 init_criterion='he', weight_init='quaternion', seed=None,
                 use_rmsnorm=True, rmsnorm_eps=1e-6):
        super(QuaternionSelfAttention, self).__init__()

        self.embed_dim = embed_dim
        self.dropout = dropout
        assert embed_dim % 4 == 0

        self.q_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.k_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.v_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                       init_criterion=init_criterion,
                                       weight_init=weight_init, seed=seed)
        self.out_proj = QuaternionLinear(embed_dim, embed_dim, bias=bias,
                                         init_criterion=init_criterion,
                                         weight_init=weight_init, seed=seed)

        self.dropout_layer = nn.Dropout(dropout)

        self.use_rmsnorm = use_rmsnorm
        if use_rmsnorm:
            self.q_norm = QuaternionRMSNorm(embed_dim, eps=rmsnorm_eps)
            self.k_norm = QuaternionRMSNorm(embed_dim, eps=rmsnorm_eps)

    def forward(self, x, attn_mask=None):
        batch_size, seq_len, _ = x.size()

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        if self.use_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        qr, qi, qj, qk = torch.chunk(q, 4, dim=-1)
        kr, ki, kj, kk = torch.chunk(k, 4, dim=-1)
        vr, vi, vj, vk = torch.chunk(v, 4, dim=-1)

        r = torch.matmul(qr, kr.transpose(-2, -1)) - torch.matmul(qi, ki.transpose(-2, -1)) - \
            torch.matmul(qj, kj.transpose(-2, -1)) - torch.matmul(qk, kk.transpose(-2, -1))
        i = torch.matmul(qr, ki.transpose(-2, -1)) + torch.matmul(qi, kr.transpose(-2, -1)) + \
            torch.matmul(qj, kk.transpose(-2, -1)) - torch.matmul(qk, kj.transpose(-2, -1))
        j = torch.matmul(qr, kj.transpose(-2, -1)) - torch.matmul(qi, kk.transpose(-2, -1)) + \
            torch.matmul(qj, kr.transpose(-2, -1)) + torch.matmul(qk, ki.transpose(-2, -1))
        k = torch.matmul(qr, kk.transpose(-2, -1)) + torch.matmul(qi, kj.transpose(-2, -1)) - \
            torch.matmul(qj, ki.transpose(-2, -1)) + torch.matmul(qk, kr.transpose(-2, -1))

        scale = math.sqrt(self.embed_dim)
        attn_scores = [r/scale, i/scale, j/scale, k/scale]
        v_components = [vr, vi, vj, vk]

        outputs = []
        for scores, v_comp in zip(attn_scores, v_components):
            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask == 0, -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout_layer(attn_weights)
            output = torch.matmul(attn_weights, v_comp)
            outputs.append(output)

        output = torch.cat(outputs, dim=-1)
        output = self.out_proj(output)

        return output
