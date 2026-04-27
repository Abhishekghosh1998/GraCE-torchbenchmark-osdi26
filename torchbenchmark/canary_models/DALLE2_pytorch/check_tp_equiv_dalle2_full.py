# # For tp=2
# torchrun --nproc_per_node=2 check_tp_equiv_dalle2_full.py \
#     --tp-size 2 --dtype fp16 --atol 1e-3 --rtol 1e-3

# # For tp=4
# torchrun --nproc_per_node=4 check_tp_equiv_dalle2_full.py \
#     --tp-size 4 --dtype fp16 --atol 1e-3 --rtol 1e-3

import os
import copy
import argparse

import torch
import torch.nn as nn
import torch.distributed as dist

from dalle2_pytorch import (
    DALLE2,
    Unet,
    Decoder,
    DiffusionPriorNetwork,
    DiffusionPrior,
    OpenAIClipAdapter,
)

from tp_dalle2 import (
    apply_dalle2_tensor_parallel,
    build_tp_group,
    _unwrap_unet_self_attn,
    _rk_ws,
)

# ---------------------- dist helpers ----------------------

def init_dist():
    if dist.is_initialized():
        return
    backend = "nccl"
    dist.init_process_group(backend=backend)

def get_local_device():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return f"cuda:{local_rank}"

def broadcast_state_dict(state):
    """Broadcast all tensors in a state_dict from rank 0."""
    for k, v in state.items():
        dist.broadcast(v, src=0)

def broadcast_tensor(t: torch.Tensor):
    """Broadcast a single tensor from rank 0 to all ranks (in-place)."""
    dist.broadcast(t, src=0)
    return t

# ---------------------- DALLE2 builder ----------------------

def build_dalle2_model(device, dtype):
    """
    Build the same DALLE2 config as the torchbenchmark canary model __init__.py.
    Uses OpenAIClipAdapter (will download weights if not cached).
    """
    clip = OpenAIClipAdapter().to(device)

    prior_network = DiffusionPriorNetwork(
        dim=512,
        depth=6,
        dim_head=64,
        heads=8,
    ).to(device, dtype=dtype)

    diffusion_prior = DiffusionPrior(
        net=prior_network,
        clip=clip,
        timesteps=1,
        cond_drop_prob=0.2,
    ).to(device, dtype=dtype)

    unet1 = Unet(
        dim=128,
        image_embed_dim=512,
        cond_dim=128,
        channels=3,
        dim_mults=(1, 2, 4, 8),
        text_embed_dim=512,
        cond_on_text_encodings=True,
    ).to(device, dtype=dtype)

    unet2 = Unet(
        dim=16,
        image_embed_dim=512,
        cond_dim=128,
        channels=3,
        dim_mults=(1, 2, 4, 8, 16),
    ).to(device, dtype=dtype)

    decoder = Decoder(
        unet=(unet1, unet2),
        image_sizes=(128, 256),
        clip=clip,
        timesteps=1,
        sample_timesteps=(1, 1),
        image_cond_drop_prob=0.1,
        text_cond_drop_prob=0.5,
    ).to(device, dtype=dtype)

    model = DALLE2(prior=diffusion_prior, decoder=decoder).to(device, dtype=dtype)
    model.eval()
    return model

def build_shared_dalle2(tp_size: int, dtype: torch.dtype):
    """
    Build a DALLE2 model with identical weights on all ranks.
    """
    init_dist()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = get_local_device()

    assert world_size % tp_size == 0, f"world_size({world_size}) % tp_size({tp_size}) != 0"

    # Build model on every rank, then overwrite weights via broadcast from rank 0.
    if rank == 0:
        print(f"[Build] world_size={world_size}, tp_size={tp_size}, device={device}, dtype={dtype}")
    torch.manual_seed(0)
    model = build_dalle2_model(device, dtype)

    # Sync weights
    state = model.state_dict()
    broadcast_state_dict(state)
    model.load_state_dict(state)
    model.eval()
    return model

# ---------------------- PRIOR: causal transformer equivalence ----------------------

def check_prior_causal_transformer(model_ref, model_tp, tp_group, atol=1e-4, rtol=1e-4):
    """
    Compare outputs of prior.net.causal_transformer between:
      - model_ref (no TP)
      - model_tp  (TP-applied)
    Using the full causal_transformer forward (with its own attn_bias logic).

    If mismatch, additionally:
      - print a small slice of outputs (rank 0)
      - run per-layer Attention / FF comparisons on *all ranks* to avoid hangs.
    """
    rank = dist.get_rank()
    device = get_local_device()

    ct_ref = model_ref.prior.net.causal_transformer
    ct_tp  = model_tp.prior.net.causal_transformer

    # Infer dim from first layer's Attention.to_q
    attn0 = ct_ref.layers[0][0]  # (Attention, FF) in ModuleList
    dim = attn0.to_q.in_features

    # Sequence length – anything reasonable works; pick 260 to match earlier runs
    B = 2
    L = 260

    if rank == 0:
        print(f"[Check][Prior] causal_transformer: dim={dim}, B={B}, L={L}")

    # Build input tokens on rank 0, broadcast to all
    if rank == 0:
        torch.manual_seed(123)
        tokens = torch.randn(B, L, dim, device=device, dtype=next(ct_ref.parameters()).dtype)
    else:
        tokens = torch.empty(B, L, dim, device=device, dtype=next(ct_ref.parameters()).dtype)
    broadcast_tensor(tokens)

    # 1) Reference forward: only rank 0 needs to run (no collectives)
    if rank == 0:
        with torch.no_grad():
            out_ref = ct_ref(tokens)
    else:
        out_ref = None

    # 2) TP forward: ALL ranks must run (RowParallel has all_reduce inside)
    with torch.no_grad():
        out_tp = ct_tp(tokens)

    # 3) Compare on rank 0, then broadcast debug flag
    if rank == 0:
        diff_tensor = (out_ref - out_tp).abs()
        diff = diff_tensor.max().item()
        denom = out_ref.abs().max().item() + 1e-8
        rel = diff / denom
        ok = torch.allclose(out_ref, out_tp, atol=atol, rtol=rtol)
        print(f"[Check][Prior] max |diff|={diff:.6e}, rel~{rel:.6e}, allclose={ok}")

        debug_flag = torch.tensor(0 if ok else 1, device=device, dtype=torch.int32)

        if not ok:
            # --- Small slice dump for inspection ---
            print("[Debug][Prior] Sample output slice (batch 0, first 5 tokens, first 5 dims):")
            print("ref:\n", out_ref[0, :5, :5])
            print("tp :\n", out_tp[0, :5, :5])
            print("diff:\n", (out_ref - out_tp)[0, :5, :5])
    else:
        ok = None
        debug_flag = torch.tensor(0, device=device, dtype=torch.int32)

    # Let everyone know if we should perform deeper debug
    dist.broadcast(debug_flag, src=0)
    debug_flag_val = int(debug_flag.item())

    # 4) Optional per-layer debug, executed on ALL ranks
    if debug_flag_val:
        if rank == 0:
            print("[Debug][Prior] Per-layer Attention / FF diffs (ignoring attn_bias):")

        # start from identical inputs on all ranks
        x_ref = tokens.clone()
        x_tp  = tokens.clone()

        for layer_idx, (layer_ref, layer_tp) in enumerate(zip(ct_ref.layers, ct_tp.layers)):
            attn_ref, ff_ref = layer_ref
            attn_tp, ff_tp   = layer_tp

            with torch.no_grad():
                # Both called on all ranks (attn_tp/ff_tp may contain collectives)
                y_ref_attn = attn_ref(x_ref)   # no collectives
                y_tp_attn  = attn_tp(x_tp)     # RowParallel: all_reduce inside

            if rank == 0:
                diff_attn = (y_ref_attn - y_tp_attn).abs().max().item()
                print(f"[Debug][Prior][Layer {layer_idx}] Attention max |diff|={diff_attn:.6e}")

            x_ref = y_ref_attn
            x_tp  = y_tp_attn

            with torch.no_grad():
                y_ref_ff = ff_ref(x_ref)   # ref FF
                y_tp_ff  = ff_tp(x_tp)     # TP FF (may include RowParallel)

            if rank == 0:
                diff_ff = (y_ref_ff - y_tp_ff).abs().max().item()
                print(f"[Debug][Prior][Layer {layer_idx}] FeedForward max |diff|={diff_ff:.6e}")

            x_ref = y_ref_ff
            x_tp  = y_tp_ff

    # `ok` is only defined on rank 0; broadcast a final flag so function returns
    if rank == 0:
        ok_tensor = torch.tensor(1 if ok else 0, device=device, dtype=torch.int32)
    else:
        ok_tensor = torch.tensor(0, device=device, dtype=torch.int32)

    dist.broadcast(ok_tensor, src=0)
    return bool(ok_tensor.item())


# ---------------------- UNet attention equivalence ----------------------

def _iter_unet_cross_attn_pairs(model_ref, model_tp):
    """
    Yield pairs (ca_ref, ca_tp) for all ResnetBlock.cross_attn modules
    in each Unet of decoder.unets.
    """
    unets_ref = model_ref.decoder.unets
    unets_tp  = model_tp.decoder.unets
    assert len(unets_ref) == len(unets_tp)

    for u_ref, u_tp in zip(unets_ref, unets_tp):
        # downs
        for pack_ref, pack_tp in zip(u_ref.downs, u_tp.downs):
            # pack = [pre_downsample, init_block, resnet_blocks, attention, post_downsample]
            _, _, res_blocks_ref, _, _ = pack_ref
            _, _, res_blocks_tp, _, _ = pack_tp
            for rb_ref, rb_tp in zip(res_blocks_ref, res_blocks_tp):
                ca_ref = getattr(rb_ref, "cross_attn", None)
                ca_tp  = getattr(rb_tp,  "cross_attn", None)
                if ca_ref is not None and ca_tp is not None:
                    yield ca_ref, ca_tp

        # ups
        for pack_ref, pack_tp in zip(u_ref.ups, u_tp.ups):
            # pack = [init_block, resnet_blocks, attention, upsample]
            _, res_blocks_ref, _, _ = pack_ref
            _, res_blocks_tp, _, _ = pack_tp
            for rb_ref, rb_tp in zip(res_blocks_ref, res_blocks_tp):
                ca_ref = getattr(rb_ref, "cross_attn", None)
                ca_tp  = getattr(rb_tp,  "cross_attn", None)
                if ca_ref is not None and ca_tp is not None:
                    yield ca_ref, ca_tp

def _iter_unet_self_attn_pairs(model_ref, model_tp):
    """
    Yield pairs (attn_ref, attn_tp) for mid self-attn and any layer self-attn, via _unwrap_unet_self_attn.
    """
    unets_ref = model_ref.decoder.unets
    unets_tp  = model_tp.decoder.unets

    for u_ref, u_tp in zip(unets_ref, unets_tp):
        # mid attention
        if hasattr(u_ref, "mid_attn"):
            attn_ref = _unwrap_unet_self_attn(u_ref.mid_attn)
            attn_tp  = _unwrap_unet_self_attn(u_tp.mid_attn)
            if attn_ref is not None and attn_tp is not None:
                yield attn_ref, attn_tp

        # downs
        for pack_ref, pack_tp in zip(u_ref.downs, u_tp.downs):
            _, _, _, maybe_attn_ref, _ = pack_ref
            _, _, _, maybe_attn_tp, _ = pack_tp
            attn_ref = _unwrap_unet_self_attn(maybe_attn_ref)
            attn_tp  = _unwrap_unet_self_attn(maybe_attn_tp)
            if attn_ref is not None and attn_tp is not None:
                yield attn_ref, attn_tp

        # ups
        for pack_ref, pack_tp in zip(u_ref.ups, u_tp.ups):
            _, _, maybe_attn_ref, _ = pack_ref
            _, _, maybe_attn_tp, _ = pack_tp
            attn_ref = _unwrap_unet_self_attn(maybe_attn_ref)
            attn_tp  = _unwrap_unet_self_attn(maybe_attn_tp)
            if attn_ref is not None and attn_tp is not None:
                yield attn_ref, attn_tp

def check_unet_cross_attn(model_ref, model_tp, tp_group, atol=1e-4, rtol=1e-4):
    """
    For each CrossAttention in all Unets:
      - build random (x, context) with correct dims
      - run ref vs TP modules
      - compare outputs
    """
    rank = dist.get_rank()
    device = get_local_device()
    ok_all = True
    idx = 0

    for ca_ref, ca_tp in _iter_unet_cross_attn_pairs(model_ref, model_tp):
        heads = ca_ref.heads
        dim_head = ca_ref.null_kv.shape[-1]
        dim = ca_ref.to_q.in_features
        ctx_dim = ca_ref.to_kv.in_features

        # shapes
        B = 2
        Nq = 260
        Nk = 260

        if rank == 0:
            print(f"[Check][UNet XAttn #{idx}] dim={dim}, ctx_dim={ctx_dim}, heads={heads}, dim_head={dim_head}, B={B}, Nq={Nq}, Nk={Nk}")

        # build inputs on rank 0, broadcast
        if rank == 0:
            torch.manual_seed(1000 + idx)
            x = torch.randn(B, Nq, dim, device=device, dtype=next(ca_ref.parameters()).dtype)
            ctx = torch.randn(B, Nk, ctx_dim, device=device, dtype=next(ca_ref.parameters()).dtype)
        else:
            x   = torch.empty(B, Nq, dim, device=device, dtype=next(ca_ref.parameters()).dtype)
            ctx = torch.empty(B, Nk, ctx_dim, device=device, dtype=next(ca_ref.parameters()).dtype)
        broadcast_tensor(x)
        broadcast_tensor(ctx)

        # ref forward only on rank 0
        if rank == 0:
            with torch.no_grad():
                out_ref = ca_ref(x, context=ctx, mask=None)
        else:
            out_ref = None

        # TP forward on all ranks
        with torch.no_grad():
            out_tp = ca_tp(x, context=ctx, mask=None)

        if rank == 0:
            diff = (out_ref - out_tp).abs().max().item()
            denom = out_ref.abs().max().item() + 1e-8
            rel = diff / denom
            ok = torch.allclose(out_ref, out_tp, atol=atol, rtol=rtol)
            print(f"[Check][UNet XAttn #{idx}] max |diff|={diff:.6e}, rel~{rel:.6e}, allclose={ok}")
            ok_all = ok_all and ok

        idx += 1

    return ok_all

def check_unet_self_attn(model_ref, model_tp, tp_group, atol=1e-4, rtol=1e-4):
    """
    For each Attention (self-attn) in Unets (mid & optional):
      - build random x with correct dim
      - run ref vs TP modules
      - compare outputs
    """
    rank = dist.get_rank()
    device = get_local_device()
    ok_all = True
    idx = 0

    for attn_ref, attn_tp in _iter_unet_self_attn_pairs(model_ref, model_tp):
        dim = attn_ref.to_q.in_features
        heads = attn_ref.heads
        dim_head = attn_ref.null_kv.shape[-1]

        B = 2
        N = 260

        if rank == 0:
            print(f"[Check][UNet SelfAttn #{idx}] dim={dim}, heads={heads}, dim_head={dim_head}, B={B}, N={N}")

        if rank == 0:
            torch.manual_seed(2000 + idx)
            x = torch.randn(B, N, dim, device=device, dtype=next(attn_ref.parameters()).dtype)
        else:
            x = torch.empty(B, N, dim, device=device, dtype=next(attn_ref.parameters()).dtype)
        broadcast_tensor(x)

        # ref forward on rank 0
        if rank == 0:
            with torch.no_grad():
                out_ref = attn_ref(x)  # these Attention modules don't take attn_bias in UNet path
        else:
            out_ref = None

        # TP forward on all ranks
        with torch.no_grad():
            out_tp = attn_tp(x)

        if rank == 0:
            diff = (out_ref - out_tp).abs().max().item()
            denom = out_ref.abs().max().item() + 1e-8
            rel = diff / denom
            ok = torch.allclose(out_ref, out_tp, atol=atol, rtol=rtol)
            print(f"[Check][UNet SelfAttn #{idx}] max |diff|={diff:.6e}, rel~{rel:.6e}, allclose={ok}")
            ok_all = ok_all and ok

        idx += 1

    return ok_all

# ---------------------- main ----------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-size", type=int, default=2, help="TP size (must divide world_size)")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()

    if args.dtype == "fp32":
        dtype = torch.float32
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16

    init_dist()
    rank = dist.get_rank()
    device = get_local_device()

    # 1) build shared base DALLE2
    base_model = build_shared_dalle2(args.tp_size, dtype=dtype)

    # 2) clone into reference & TP models
    if rank == 0:
        print("[Build] Cloning models for reference and TP versions...")
    model_ref = copy.deepcopy(base_model).to(device)
    model_ref.eval()

    model_tp = copy.deepcopy(base_model).to(device)
    model_tp.eval()

    # 3) apply TP to model_tp
    tp_group = build_tp_group(args.tp_size)
    apply_dalle2_tensor_parallel(model_tp, tp_group, verbose=(rank == 0))

    # 4) Run checks
    if rank == 0:
        print("\n=== Checking prior causal transformer ===")
    ok_prior = check_prior_causal_transformer(model_ref, model_tp, tp_group, atol=args.atol, rtol=args.rtol)

    if rank == 0:
        print("\n=== Checking UNet cross-attention modules ===")
    ok_xattn = check_unet_cross_attn(model_ref, model_tp, tp_group, atol=args.atol, rtol=args.rtol)

    if rank == 0:
        print("\n=== Checking UNet self-attention modules ===")
    ok_self = check_unet_self_attn(model_ref, model_tp, tp_group, atol=args.atol, rtol=args.rtol)

    ok_all = ok_prior and ok_xattn and ok_self

    dist.barrier()
    if rank == 0:
        print("\n================ SUMMARY ================")
        print(f"Prior causal_transformer  equivalence: {ok_prior}")
        print(f"UNet cross-attention      equivalence: {ok_xattn}")
        print(f"UNet self-attention       equivalence: {ok_self}")
        print(f"OVERALL TP equivalence (for all TP-touched submodules): {ok_all}")
        print("=========================================")

if __name__ == "__main__":
    main()
