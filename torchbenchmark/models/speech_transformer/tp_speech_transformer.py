# Megatron-style Tensor Parallel sharding for Speech Transformer
# Works for Encoder/Decoder MultiHeadAttention and PositionwiseFeedForward
# TP=1 and TP>1 are mathematically equivalent.

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# functional collectives (compile-friendly); fallback to regular all_reduce
try:
    from torch.distributed._functional_collectives import all_reduce as fc_all_reduce
except Exception:
    fc_all_reduce = None


# ---------------- tiny TP linear layers ----------------

def _rk_ws(group):
    return dist.get_rank(group), dist.get_world_size(group)

class ColumnParallelLinear(nn.Module):
    """
    Split OUT features across ranks; input is full; output is sharded last-dim.
    """
    def __init__(self, in_features, out_features, bias=True, group=None, device=None, dtype=None):
        super().__init__()
        assert group is not None
        self.group = group
        rk, ws = _rk_ws(group)
        assert out_features % ws == 0, f"ColumnParallel: out({out_features}) % tp({ws}) != 0"
        self.out_per_rank = out_features // ws
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(self.out_per_rank, device=device, dtype=dtype)) if bias else None
        self.reset_parameters(in_features)

    def reset_parameters(self, in_features):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_full):
        return F.linear(x_full, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """
    Split IN features across ranks; local partial matmul -> all-reduce SUM -> full output.
    We optionally pad OUT to a multiple for compiler friendliness.
    """
    def __init__(self, in_features, out_features, bias=True, group=None, device=None, dtype=None, pad_multiple: int = 64):
        super().__init__()
        assert group is not None
        self.group = group
        rk, ws = _rk_ws(group)
        assert in_features % ws == 0, f"RowParallel: in({in_features}) % tp({ws}) != 0"
        self.in_per_rank = in_features // ws

        self.out_features = out_features
        self.pad_multiple = pad_multiple
        self.padded_out = ((out_features + pad_multiple - 1) // pad_multiple) * pad_multiple

        self.weight = nn.Parameter(torch.empty(self.padded_out, self.in_per_rank, device=device, dtype=dtype))
        self.bias   = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype)) if bias else None
        self.reset_parameters(in_features)

    def reset_parameters(self, in_features):
        nn.init.kaiming_uniform_(self.weight[:self.out_features], a=math.sqrt(5))
        if self.padded_out > self.out_features:
            with torch.no_grad():
                self.weight[self.out_features:].zero_()
        if self.bias is not None:
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_local):
        # x_local: (..., in_per_rank)
        y_partial_padded = F.linear(x_local, self.weight, bias=None)
        y_partial_padded = torch.ops.aten._to_copy(y_partial_padded, memory_format=torch.contiguous_format)
        if fc_all_reduce is not None:
            y_full_padded = fc_all_reduce(y_partial_padded, "sum", self.group)
        else:
            dist.all_reduce(y_partial_padded, op=dist.ReduceOp.SUM, group=self.group)
            y_full_padded = y_partial_padded
        y_full = y_full_padded[..., : self.out_features]
        y_full = torch.ops.aten._to_copy(y_full, memory_format=torch.contiguous_format)
        if self.bias is not None:
            y_full = y_full + self.bias
        return y_full


# ---------------- helpers ----------------

def _chunk(param, tp, dim, rk):
    return torch.chunk(param.detach(), tp, dim=dim)[rk].contiguous()

def _copy_row_weight_padded(m: nn.Module, W: torch.Tensor, b: torch.Tensor | None, tp: int, rk: int, dim_in: int):
    # shard W over IN (dim=dim_in), zero-pad tail if needed
    w_shard = torch.chunk(W, tp, dim=dim_in)[rk].contiguous()
    with torch.no_grad():
        if m.weight.size(0) == w_shard.size(0):
            m.weight.copy_(w_shard)
        else:
            m.weight.zero_()
            m.weight[: w_shard.size(0), :].copy_(w_shard)
        if getattr(m, "bias", None) is not None and b is not None:
            m.bias.copy_(b)


# ---------------- patchers for MHA & FFN ----------------

def _tp_wrap_mha(mha: nn.Module, group, verbose=False):
    """
    Shard MultiHeadAttention (attention.py):
      - w_qs / w_ks / w_vs -> ColumnParallel over out_dim = n_head * d_k/d_v
      - fc                 -> RowParallel over in_dim = n_head * d_v
      - heads are split evenly across ranks; forward uses local heads only.
    """
    assert mha.__class__.__name__ == "MultiHeadAttention", "Expected MultiHeadAttention"

    rk, tp = _rk_ws(group)
    dev = next(mha.parameters()).device
    dt  = next(mha.parameters()).dtype

    n_head_total = mha.n_head
    d_k, d_v = mha.d_k, mha.d_v
    assert n_head_total % tp == 0, f"n_head({n_head_total}) must be divisible by tp({tp})"
    n_head_local = n_head_total // tp

    # Q/K/V (Column-parallel, split along OUT = n_head * d_k/d_v)
    in_features = mha.w_qs.in_features
    out_q = n_head_total * d_k
    out_k = n_head_total * d_k
    out_v = n_head_total * d_v

    q_col = ColumnParallelLinear(in_features, out_q, bias=mha.w_qs.bias is not None, group=group, device=dev, dtype=dt)
    k_col = ColumnParallelLinear(in_features, out_k, bias=mha.w_ks.bias is not None, group=group, device=dev, dtype=dt)
    v_col = ColumnParallelLinear(in_features, out_v, bias=mha.w_vs.bias is not None, group=group, device=dev, dtype=dt)

    with torch.no_grad():
        q_col.weight.copy_(_chunk(mha.w_qs.weight, tp, dim=0, rk=rk))
        k_col.weight.copy_(_chunk(mha.w_ks.weight, tp, dim=0, rk=rk))
        v_col.weight.copy_(_chunk(mha.w_vs.weight, tp, dim=0, rk=rk))
        if mha.w_qs.bias is not None:
            q_col.bias.copy_(_chunk(mha.w_qs.bias, tp, dim=0, rk=rk))
        if mha.w_ks.bias is not None:
            k_col.bias.copy_(_chunk(mha.w_ks.bias, tp, dim=0, rk=rk))
        if mha.w_vs.bias is not None:
            v_col.bias.copy_(_chunk(mha.w_vs.bias, tp, dim=0, rk=rk))

    mha.w_qs, mha.w_ks, mha.w_vs = q_col, k_col, v_col

    # fc (Row-parallel over IN = n_head * d_v)
    fc_in = n_head_total * d_v
    fc_out = mha.fc.out_features
    fc_row = RowParallelLinear(fc_in, fc_out, bias=mha.fc.bias is not None, group=group, device=dev, dtype=dt)

    with torch.no_grad():
        _copy_row_weight_padded(fc_row, mha.fc.weight, mha.fc.bias, tp, rk, dim_in=1)

    mha.fc = fc_row

    # Store head counts: make module use *local* heads inside its forward
    mha._tp_total_heads = n_head_total
    mha.n_head = n_head_local

    # Monkeypatch a TP-aware forward that only uses local heads and row-parallel fc
    _install_mha_tp_forward(mha)

    if verbose and rk == 0:
        print(f"[TP] MHA: heads {n_head_total} -> {n_head_local} per-rank | Q/K/V col, FC row")


def _install_mha_tp_forward(mha: nn.Module):
    """Replace .forward with a version that respects local heads & sharded linears."""
    def tp_forward(q, k, v, mask=None):
        d_k, d_v, n_head_local = mha.d_k, mha.d_v, mha.n_head
        sz_b, len_q, _ = q.size()
        sz_b, len_k, _ = k.size()
        sz_b, len_v, _ = v.size()

        residual = q

        # ColumnParallel Q/K/V already return local head slices: last dim = n_head_local*d_{k|v}
        q = mha.w_qs(q).view(sz_b, len_q, n_head_local, d_k)
        k = mha.w_ks(k).view(sz_b, len_k, n_head_local, d_k)
        v = mha.w_vs(v).view(sz_b, len_v, n_head_local, d_v)

        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)  # (n_local*b) x lq x dk
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)  # (n_local*b) x lk x dk
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)  # (n_local*b) x lv x dv

        if mask is not None:
            mask_rep = mask.repeat(n_head_local, 1, 1)  # (n_local*b) x .. x ..
        else:
            mask_rep = None

        # Scaled dot-product attention (unchanged)
        output, attn = mha.attention(q, k, v, mask=mask_rep)

        # reshape back to (b, lq, n_local*dv)
        output = output.view(n_head_local, sz_b, len_q, d_v)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)

        # RowParallel fc produces full, bias-added output (all-reduced inside)
        output = mha.dropout(mha.fc(output))
        output = mha.layer_norm(output + residual)
        return output, attn
    mha.forward = tp_forward


def _tp_wrap_ffn(ffn: nn.Module, group, verbose=False):
    """
    Shard PositionwiseFeedForward (module.py):
      - w_1: ColumnParallel (d_model -> d_ff)
      - w_2: RowParallel   (d_ff_local -> d_model) with all-reduce
    """
    assert ffn.__class__.__name__ in ("PositionwiseFeedForward", "PositionwiseFeedForwardUseConv")
    if ffn.__class__.__name__ == "PositionwiseFeedForwardUseConv":
        # skip conv variant for now
        return

    rk, tp = _rk_ws(group)
    dev = next(ffn.parameters()).device
    dt  = next(ffn.parameters()).dtype

    d_model = ffn.w_1.in_features
    d_ff    = ffn.w_1.out_features

    # w_1 -> Column
    w1_col = ColumnParallelLinear(d_model, d_ff, bias=ffn.w_1.bias is not None, group=group, device=dev, dtype=dt)
    with torch.no_grad():
        w1_col.weight.copy_(_chunk(ffn.w_1.weight, tp, dim=0, rk=rk))
        if ffn.w_1.bias is not None:
            w1_col.bias.copy_(_chunk(ffn.w_1.bias, tp, dim=0, rk=rk))
    ffn.w_1 = w1_col

    # w_2 -> Row
    w2_row = RowParallelLinear(d_ff, d_model, bias=ffn.w_2.bias is not None, group=group, device=dev, dtype=dt)
    with torch.no_grad():
        _copy_row_weight_padded(w2_row, ffn.w_2.weight, ffn.w_2.bias, tp, rk, dim_in=1)
    ffn.w_2 = w2_row

    # forward stays the same: ReLU -> w_2(row) -> dropout -> +residual -> norm
    if verbose and rk == 0:
        print(f"[TP] FFN: Col({d_model}->{d_ff}) then Row({d_ff}->{d_model})")


# ---------------- public API ----------------

def apply_speech_transformer_tp(model: nn.Module, tp_group, verbose=False):
    """
    model: speech_transformer.transformer.Transformer
    Wrap all MHA and FFN modules in Encoder/Decoder.
    """
    # Encoder layers
    enc = model.encoder
    for layer in enc.layer_stack:
        _tp_wrap_mha(layer.slf_attn, tp_group, verbose)
        _tp_wrap_ffn(layer.pos_ffn, tp_group, verbose)

    # Decoder layers
    dec = model.decoder
    for layer in dec.layer_stack:
        _tp_wrap_mha(layer.slf_attn, tp_group, verbose)
        _tp_wrap_mha(layer.enc_attn, tp_group, verbose)
        _tp_wrap_ffn(layer.pos_ffn, tp_group, verbose)
    return model


def build_tp_group(tp_size: int):
    assert dist.is_initialized()
    ws = dist.get_world_size()
    assert ws % tp_size == 0, "world_size must be a multiple of tp_size"
    if ws == tp_size:
        return dist.group.WORLD
    rk = dist.get_rank()
    dp_id = rk // tp_size
    start = dp_id * tp_size
    ranks = list(range(start, start + tp_size))
    return dist.new_group(ranks=ranks)


def maybe_init_dist_and_apply_tp_speech(model: nn.Module, tp_size: int, use_cuda: bool, verbose=False):
    """
    Call after model is constructed and moved to device; before torch.compile.
    """
    if tp_size <= 1:
        return model
    backend = "nccl" if use_cuda else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    tp_group = build_tp_group(tp_size)

    # quick sanity: require n_head divisible by tp
    enc_heads = model.encoder.n_head
    dec_heads = model.decoder.n_head
    print(f"{enc_heads=}, {dec_heads=}")
    rk, tp = _rk_ws(tp_group)
    assert enc_heads % tp == 0 and dec_heads % tp == 0, \
        f"n_head must be divisible by tp: enc {enc_heads}, dec {dec_heads}, tp {tp}"

    return apply_speech_transformer_tp(model, tp_group, verbose=verbose)
