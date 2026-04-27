# torchbenchmark/canary_models/DALLE2_pytorch/tp_dalle2.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from einops import rearrange, repeat

def _exists(x):
    return x is not None

# functional collectives for torch.compile friendliness
try:
    from torch.distributed._functional_collectives import all_reduce as fc_all_reduce
except Exception:
    fc_all_reduce = None

# ---------- tiny TP linear layers (Megatron-style) ----------

def _rk_ws(group):
    return dist.get_rank(group), dist.get_world_size(group)

class ColumnParallelLinear(nn.Module):
    """
    Split OUT features across ranks; input is full; output is sharded along last dim.
    No collectives in forward.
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
    Split IN features across ranks; local partial matmul -> all-reduce (SUM)
    -> full, replicated output. Pads OUT rows to keep compilers happy.
    Expects input to be ALREADY sharded along last dim: [..., in_per_rank].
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

    def forward(self, x_sharded):
        # x_sharded: [..., in_per_rank]
        y_partial_padded = F.linear(x_sharded, self.weight, bias=None)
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

class RowParallelLinearFullIn(nn.Module):
    """
    Row-parallel linear that takes a FULL input along last dim and shards
    internally over IN features, with all-reduce SUM to produce full output.

    From the outside it behaves exactly like nn.Linear(in_features, out_features).
    """
    def __init__(self, in_features, out_features, bias=True,
                 group=None, device=None, dtype=None, pad_multiple: int = 64):
        super().__init__()
        assert group is not None
        self.group = group
        rk, ws = _rk_ws(group)
        self.rank = rk
        self.tp = ws
        assert in_features % ws == 0, f"RowParallelFullIn: in({in_features}) % tp({ws}) != 0"

        self.in_features = in_features
        self.in_per_rank = in_features // ws

        self.out_features = out_features
        self.pad_multiple = pad_multiple
        self.padded_out = ((out_features + pad_multiple - 1) // pad_multiple) * pad_multiple

        self.weight = nn.Parameter(
            torch.empty(self.padded_out, self.in_per_rank, device=device, dtype=dtype)
        )
        self.bias = nn.Parameter(
            torch.empty(out_features, device=device, dtype=dtype)
        ) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight[:self.out_features], a=math.sqrt(5))
        if self.padded_out > self.out_features:
            with torch.no_grad():
                self.weight[self.out_features:].zero_()
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_full):
        # x_full: [..., in_features], same on all ranks
        start = self.rank * self.in_per_rank
        end   = (self.rank + 1) * self.in_per_rank
        x_sharded = x_full[..., start:end].contiguous()  # [..., in_per_rank]

        y_partial_padded = F.linear(x_sharded, self.weight, bias=None)
        y_partial_padded = torch.ops.aten._to_copy(
            y_partial_padded, memory_format=torch.contiguous_format
        )

        if fc_all_reduce is not None:
            y_full_padded = fc_all_reduce(y_partial_padded, "sum", self.group)
        else:
            dist.all_reduce(y_partial_padded, op=dist.ReduceOp.SUM, group=self.group)
            y_full_padded = y_partial_padded

        y_full = y_full_padded[..., : self.out_features]
        y_full = torch.ops.aten._to_copy(
            y_full, memory_format=torch.contiguous_format
        )

        if self.bias is not None:
            y_full = y_full + self.bias
        return y_full

# ---------- helpers ----------

def _chunk(param, tp, dim, rk):
    return torch.chunk(param.detach(), tp, dim=dim)[rk].contiguous()

def _copy_row_weight_padded(m: nn.Module, W: torch.Tensor, b: torch.Tensor | None, tp: int, rk: int, dim_in: int):
    """
    Generic copy for RowParallelLinear/RowParallelLinearFullIn with padded OUT rows.
    Shard W over IN (dim=dim_in), copy into top rows of m.weight, zero pad tail.
    """
    w_shard = torch.chunk(W, tp, dim=dim_in)[rk].contiguous()  # (out_total, in_local)
    with torch.no_grad():
        if m.weight.size(0) == w_shard.size(0):
            m.weight.copy_(w_shard)
        else:
            m.weight.zero_()
            m.weight[: w_shard.size(0), :].copy_(w_shard)
        if getattr(m, "bias", None) is not None and b is not None:
            m.bias.copy_(b)

# ---------- where to patch in dalle2_pytorch ----------

def _is_attention(obj):
    # dalle2_pytorch.dalle2_pytorch.Attention
    return obj.__class__.__name__ == "Attention"

def _is_cross_attention(obj):
    # dalle2_pytorch.dalle2_pytorch.CrossAttention
    return obj.__class__.__name__ == "CrossAttention"

def _is_feedforward(obj):
    # FeedForward returns nn.Sequential; detect by 2 Linear inside (first expands, last projects)
    if not isinstance(obj, nn.Sequential): return False
    lins = [m for m in obj if isinstance(m, nn.Linear)]
    return len(lins) >= 2

def _unwrap_unet_self_attn(container):
    # container is RearrangeToSequence(Residual(Attention(...)))
    if container.__class__.__name__ != "RearrangeToSequence":
        return None
    inner = getattr(container, "fn", None)
    if inner is None or inner.__class__.__name__ != "Residual":
        return None
    attn = getattr(inner, "fn", None)
    if attn is None or not _is_attention(attn):
        return None
    return attn

# ---------- patchers ----------

def _tp_wrap_causal_attn(attn, group, verbose=False):
    """
    TP for dalle2_pytorch.Attention (prior / UNet self-attn).

    New, simpler strategy:
      - DO NOT touch to_q, to_kv, null_kv, rotary, or forward logic.
      - Only replace to_out[0] with RowParallelLinearFullIn over IN = heads * dim_head.
      - RowParallelLinearFullIn behaves exactly like dense Linear from the outside.
    """
    rk, tp = _rk_ws(group)

    heads_total = attn.heads
    dim_head = attn.null_kv.shape[-1]
    inner_dim = heads_total * dim_head

    dev = attn.to_q.weight.device
    dt  = attn.to_q.weight.dtype

    out_linear = attn.to_out[0]
    rest = list(attn.to_out[1:])  # e.g. dropout / norm / whatever

    assert out_linear.in_features == inner_dim, \
        f"Expected to_out.in_features={inner_dim}, got {out_linear.in_features}"

    out_row = RowParallelLinearFullIn(
        in_features=inner_dim,
        out_features=out_linear.out_features,
        bias=(out_linear.bias is not None),
        group=group,
        device=dev,
        dtype=dt,
    )
    _copy_row_weight_padded(out_row, out_linear.weight, out_linear.bias, tp, rk, dim_in=1)

    attn.to_out = nn.Sequential(out_row, *rest)

    if verbose and rk == 0:
        print(f"[TP] self attn: heads {heads_total}, dim_head={dim_head}, "
              f"to_out RowParallelFullIn({inner_dim}->{out_linear.out_features})")

    return attn

def _tp_wrap_cross_attn(ca, group, verbose=False):
    """
    TP for dalle2_pytorch.CrossAttention (UNet).

    Same strategy: only replace to_out[0] with RowParallelLinearFullIn; keep
    original forward logic and Q/KV/null_kv exactly as-is.
    """
    rk, tp = _rk_ws(group)

    heads_total = ca.heads
    dim_head = ca.null_kv.shape[-1]
    inner_dim = heads_total * dim_head

    dev = ca.to_q.weight.device
    dt  = ca.to_q.weight.dtype

    out_linear = ca.to_out[0]
    rest = list(ca.to_out[1:])

    assert out_linear.in_features == inner_dim, \
        f"Expected CrossAttention.to_out.in_features={inner_dim}, got {out_linear.in_features}"

    out_row = RowParallelLinearFullIn(
        in_features=inner_dim,
        out_features=out_linear.out_features,
        bias=(out_linear.bias is not None),
        group=group,
        device=dev,
        dtype=dt,
    )
    _copy_row_weight_padded(out_row, out_linear.weight, out_linear.bias, tp, rk, dim_in=1)

    ca.to_out = nn.Sequential(out_row, *rest)

    if verbose and rk == 0:
        print(f"[TP] cross attn: heads {heads_total}, dim_head={dim_head}, "
              f"to_out RowParallelFullIn({inner_dim}->{out_linear.out_features})")
    return ca

def _tp_wrap_feedforward(ff: nn.Sequential, group, verbose=False):
    """
    FeedForward is nn.Sequential([... Linear(dim, 2*inner) -> SwiGLU -> ... -> Linear(inner, dim)])
    Strategy: first Linear Column, last Linear Row (input is sharded for last).
    """
    rk, tp = _rk_ws(group)
    dev = next(ff.parameters()).device
    dt  = next(ff.parameters()).dtype

    # find first and last Linear
    lins = [(i, m) for i, m in enumerate(ff) if isinstance(m, nn.Linear)]
    if len(lins) < 2:
        return
    (i0, lin0), (i1, lin1) = lins[0], lins[-1]
    in0, out0 = lin0.in_features, lin0.out_features
    in1, out1 = lin1.in_features, lin1.out_features

    # first Linear -> Column (produces sharded hidden)
    col = ColumnParallelLinear(in0, out0, bias=(lin0.bias is not None), group=group, device=dev, dtype=dt)
    with torch.no_grad():
        col.weight.copy_(_chunk(lin0.weight, tp, dim=0, rk=rk))
        if lin0.bias is not None:
            col.bias.copy_(_chunk(lin0.bias, tp, dim=0, rk=rk))
    ff[i0] = col

    # last Linear -> Row (consumes sharded hidden)
    row = RowParallelLinear(in1, out1, bias=(lin1.bias is not None), group=group, device=dev, dtype=dt)
    with torch.no_grad():
        _copy_row_weight_padded(row, lin1.weight, lin1.bias, tp, rk, dim_in=1)
    ff[i1] = row

    if verbose and rk == 0:
        print(f"[TP] FeedForward: Col({in0}->{out0}) then Row({in1}->{out1})")

# ---------- public API ----------

def tp_wrap_prior(prior, group, verbose=False):
    """
    Apply TP to DiffusionPriorNetwork.causal_transformer:

      - Attention: TP (MQA-style) via _tp_wrap_causal_attn
      - FeedForward: left fully replicated for correctness (no TP)

    We intentionally skip TP-ing the prior's FeedForward blocks because their
    structure/Sequential layout is different from the Unet's FF, and the generic
    `_tp_wrap_feedforward` heuristic (first/last Linear) introduces numerical
    mismatches (see checker output).
    """
    if prior is None:
        return
    ct = prior.net.causal_transformer
    for layer in ct.layers:  # each is ModuleList[Attention, FF]
        attn, ff = layer
        _tp_wrap_causal_attn(attn, group, verbose)
        # DO NOT TP the FeedForward in the prior:
        # _tp_wrap_feedforward(ff, group, verbose)


def tp_wrap_unet(unet, group, verbose=False):
    """
    Apply TP to:
      - mid self-attn: MQA (Q Col, OUT Row)
      - all ResnetBlock.cross_attn (if present): MHA (Q/KV Col, OUT Row)
      - optional self-attn in downs/ups (wrapped by RearrangeToSequence(Residual(Attention)))
    """
    # mid attention
    if hasattr(unet, "mid_attn") and isinstance(unet.mid_attn, nn.Module):
        attn = _unwrap_unet_self_attn(unet.mid_attn)
        if attn is not None:
            _tp_wrap_causal_attn(attn, group, verbose)

    # downs: resnet blocks & optional layer self-attn
    for pack in unet.downs:
        # pack = [pre_downsample, init_block, resnet_blocks, attention, post_downsample]
        _, _, res_blocks, maybe_attn, _ = pack
        for rb in res_blocks:
            ca = getattr(rb, "cross_attn", None)
            if ca is not None:
                _tp_wrap_cross_attn(ca, group, verbose)
        attn = _unwrap_unet_self_attn(maybe_attn)
        if attn is not None:
            _tp_wrap_causal_attn(attn, group, verbose)

    # ups
    for pack in unet.ups:
        # pack = [init_block, resnet_blocks, attention, upsample]
        _, res_blocks, maybe_attn, _ = pack
        for rb in res_blocks:
            ca = getattr(rb, "cross_attn", None)
            if ca is not None:
                _tp_wrap_cross_attn(ca, group, verbose)
        attn = _unwrap_unet_self_attn(maybe_attn)
        if attn is not None:
            _tp_wrap_causal_attn(attn, group, verbose)

def apply_dalle2_tensor_parallel(model, tp_group, verbose=False):
    """
    model: DALLE2(prior, decoder)
    """
    tp_wrap_prior(model.prior, tp_group, verbose)
    for u in model.decoder.unets:
        tp_wrap_unet(u, tp_group, verbose)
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

def maybe_init_dist_and_apply_tp_dalle2(model, tp_size: int, use_cuda: bool, verbose=False):
    """
    Call after DALLE2 is constructed and moved to device; before torch.compile.
    Set env TP_SIZE to control (defaults to 1).
    """
    if tp_size <= 1:
        return model
    backend = "nccl" if use_cuda else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    tp_group = build_tp_group(tp_size)
    return apply_dalle2_tensor_parallel(model, tp_group, verbose=verbose)
