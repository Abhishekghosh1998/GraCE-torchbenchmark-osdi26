# torchbenchmark/models/vision_maskrcnn/tp_maskrcnn.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# compile-friendly functional all_reduce if available
try:
    from torch.distributed._functional_collectives import all_reduce as fc_all_reduce
except Exception:
    fc_all_reduce = None

# ----------- process-group registry (avoid pickling PGs in modules) ------------
_TP_GROUPS = {}
def _reg_pg(pg):
    gid = id(pg)
    _TP_GROUPS[gid] = pg
    return gid
def _get_pg(gid):
    return _TP_GROUPS[gid]
def _rk_ws(group):
    return dist.get_rank(group), dist.get_world_size(group)

# -------------------- tiny TP linears --------------------

class ColumnParallelLinear(nn.Module):
    """Split OUT features across ranks; input is full; output is local shard."""
    def __init__(self, in_features, out_features, bias=True, group=None, device=None, dtype=None):
        super().__init__()
        assert group is not None
        self._gid = _reg_pg(group)
        rk, ws = _rk_ws(group)
        assert out_features % ws == 0, f"out_features({out_features}) % tp({ws}) != 0"
        self.out_per_rank = out_features // ws
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(self.out_per_rank, device=device, dtype=dtype)) if bias else None
        self.reset_parameters(in_features)

    def reset_parameters(self, in_features):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)  # local shard

class RowParallelLinear(nn.Module):
    """Split IN features across ranks; consumes local input shard; all-reduce => full output."""
    def __init__(self, in_features, out_features, bias=True, group=None, device=None, dtype=None):
        super().__init__()
        assert group is not None
        self._gid = _reg_pg(group)
        rk, ws = _rk_ws(group)
        assert in_features % ws == 0, f"in_features({in_features}) % tp({ws}) != 0"
        self.in_per_rank = in_features // ws
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.weight.size(1)
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_local):
        # x_local[..., in_per_rank]
        y_partial = F.linear(x_local, self.weight, bias=None)  # (..., out_features)
        pg = _get_pg(self._gid)
        if fc_all_reduce is not None:
            y_full = fc_all_reduce(y_partial, "sum", pg)
        else:
            dist.all_reduce(y_partial, op=dist.ReduceOp.SUM, group=pg)
            y_full = y_partial
        if self.bias is not None:
            y_full = y_full + self.bias
        return y_full  # full, replicated

# -------------------- utils --------------------

@torch.no_grad()
def _copy_col_linear(col: ColumnParallelLinear, src: nn.Linear, tp: int, rk: int):
    # shard along OUT (dim=0)
    w_chunk = torch.chunk(src.weight, tp, dim=0)[rk].contiguous()
    col.weight.copy_(w_chunk)
    if col.bias is not None and src.bias is not None:
        b_chunk = torch.chunk(src.bias, tp, dim=0)[rk].contiguous()
        col.bias.copy_(b_chunk)

@torch.no_grad()
def _copy_row_linear(row: RowParallelLinear, src: nn.Linear, tp: int, rk: int):
    # shard along IN (dim=1)
    w_chunk = torch.chunk(src.weight, tp, dim=1)[rk].contiguous()
    row.weight.copy_(w_chunk)
    if row.bias is not None and src.bias is not None:
        row.bias.copy_(src.bias)

def _find_box_head_and_pred(model):
    # torchvision MaskRCNN: model.roi_heads.box_head is FastRCNNConvFCHead with fc6/fc7
    #                       model.roi_heads.box_predictor has cls_score & bbox_pred
    rh = model.roi_heads
    bh = rh.box_head
    bp = rh.box_predictor
    assert hasattr(bh, "fc7") and isinstance(bh.fc7, nn.Linear), "Unexpected box_head structure"
    assert hasattr(bp, "cls_score") and hasattr(bp, "bbox_pred"), "Unexpected box_predictor structure"
    assert isinstance(bp.cls_score, nn.Linear) and isinstance(bp.bbox_pred, nn.Linear)
    return bh, bp

# -------------------- main surgery --------------------

def apply_maskrcnn_tensor_parallel(model: nn.Module, tp_group, *, verbose=False):
    rk, tp = _rk_ws(tp_group)

    box_head, box_pred = _find_box_head_and_pred(model)
    dev = box_head.fc7.weight.device
    dt = box_head.fc7.weight.dtype

    # Keep fc6 replicated (full features). Shard at fc7 OUT, then consume sharded features
    # in both classification and bbox heads via RowParallel (IN sharded) + allreduce.
    fc7_old = box_head.fc7
    out = fc7_old.out_features
    _ = fc7_old.in_features  # full input
    assert out % tp == 0, f"fc7.out_features({out}) % tp({tp}) != 0"

    fc7_new = ColumnParallelLinear(fc7_old.in_features, fc7_old.out_features,
                                   bias=(fc7_old.bias is not None), group=tp_group, device=dev, dtype=dt)
    _copy_col_linear(fc7_new, fc7_old, tp, rk)
    box_head.fc7 = fc7_new  # now fc7 returns local shard of size out/tp

    # Replace predictors to consume local fc7 shard:
    cls_old: nn.Linear = box_pred.cls_score
    bbox_old: nn.Linear = box_pred.bbox_pred

    # IN for predictors is fc7.out_features; with TP we feed local chunk => in_features/tp per rank
    assert cls_old.in_features == out and bbox_old.in_features == out, "Predictor dims mismatch fc7.out_features"
    cls_new = RowParallelLinear(cls_old.in_features, cls_old.out_features,
                                bias=(cls_old.bias is not None), group=tp_group, device=dev, dtype=dt)
    bbox_new = RowParallelLinear(bbox_old.in_features, bbox_old.out_features,
                                 bias=(bbox_old.bias is not None), group=tp_group, device=dev, dtype=dt)
    _copy_row_linear(cls_new, cls_old, tp, rk)
    _copy_row_linear(bbox_new, bbox_old, tp, rk)

    box_pred.cls_score = cls_new
    box_pred.bbox_pred = bbox_new

    if verbose and rk == 0:
        print(f"[TP][MaskRCNN] Sharded box head: fc7 ColumnParallel, "
              f"cls_score & bbox_pred RowParallel (tp={tp}).")

    return model

# -------------------- dist helpers --------------------

def build_tp_group(tp_size: int):
    assert dist.is_initialized()
    ws = dist.get_world_size()
    assert ws % tp_size == 0, "world_size must be a multiple of tp_size"
    if ws == tp_size:
        return dist.group.WORLD
    rk = dist.get_rank()
    dp_idx = rk // tp_size
    start = dp_idx * tp_size
    ranks = list(range(start, start + tp_size))
    return dist.new_group(ranks=ranks)

def maybe_init_dist_and_apply_tp_maskrcnn(model, tp_size: int, use_cuda: bool, verbose: bool = False):
    if tp_size <= 1:
        return model
    backend = "nccl" if use_cuda else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    tp_group = build_tp_group(tp_size)
    return apply_maskrcnn_tensor_parallel(model, tp_group, verbose=verbose)
