"""Measure 16K SFA forward and SFAG backward on one Ascend950DT in a fresh process."""

import argparse
import gc
import json
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch


def binding_caches():
    """Count each backing storage once, including views into the same activation."""
    entries, storages = {}, {}
    for name in ("_smla_launch", "_sfa_launch"):
        module = sys.modules.get("flash_lab_dsl.operators._sparse_forward." + name)
        cache = getattr(module, "_BINDING_CACHE", {})
        entries[name] = len(cache)
        for tensor, _ in cache.values():
            storage = tensor.untyped_storage()
            storages[tensor.device, storage.data_ptr()] = storage.nbytes()
    return {"entries": entries, "unique_storage_bytes": sum(storages.values())}


def emit(**fields):
    print(json.dumps(fields), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-route", choices=("native", "suffix"), required=True)
    parser.add_argument("--iterations", type=int, default=15, help="measured iterations after one warmup")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--forward-only", action="store_true", help="measure SFA forward without loading SFAG")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    import torch
    import torch_npu

    if not torch.npu.is_available():
        raise RuntimeError("No visible NPU")
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    sku = torch.npu.get_device_name(device)
    if not sku.startswith("Ascend950DT"):
        raise RuntimeError(f"Expected Ascend950DT, found {sku}")

    from flashinfer.catlass_dsl.attention.sfa_a5dt_v3 import sfa64_v3, sparse_flash_attention
    if not args.forward_only:
        from flashinfer.catlass_dsl.attention.sfag_a5dt import run_sfag

    if not Path(sfa64_v3.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise RuntimeError("The imported SFA is outside this checkout; run python -m tools.check_sfa_16k_memory")
    emit(device=str(device), sku=sku, forward=sfa64_v3.__file__, torch=str(torch.__version__),
         torch_npu=str(torch_npu.__version__), catlass_dsl=version("ascend-catlass-dsl"),
         forward_only=args.forward_only)
    seq, heads, width = 16384, 64, 2048
    scale = 576 ** -0.5
    cols = torch.arange(width, dtype=torch.int32)
    visible = torch.arange(1, seq + 1, dtype=torch.int32)[:, None]
    host_ids = cols.expand(seq, -1).masked_fill(cols >= visible, -1).reshape(1, seq, 1, width)
    suffix_rows = []
    launch = sfa64_v3._launch_full_suffix

    def observed(*tensors, **options):
        prefix = launch(*tensors, **options)
        suffix_rows.append(seq - prefix)
        return prefix

    def zeros(shape):
        return torch_npu.npu_format_cast(torch.zeros(shape, dtype=torch.bfloat16, device=device), 2)

    def live():
        torch.npu.synchronize(device)
        return torch.npu.memory_allocated(device)

    def step():
        q, qr = zeros((1, seq, heads, 512)), zeros((1, seq, heads, 64))
        k, kr = zeros((1, seq, 1, 512)), zeros((1, seq, 1, 64))
        ids = torch_npu.npu_format_cast(host_ids.to(device), 2)
        out, mx, sm = sparse_flash_attention(
            q, k, k, ids, query_rope=qr, key_rope=kr, scale_value=scale,
            attention_mode=2, return_softmax_lse=True,
        )
        forward_live = live()
        if len(suffix_rows) != 1 or ("suffix" if suffix_rows[0] else "native") != args.expect_route:
            raise AssertionError(f"Unexpected suffix launches/row counts: {suffix_rows}")
        stats_shape = (1, 1, seq, heads)
        if out.shape != q.shape or mx.shape != stats_shape or sm.shape != stats_shape:
            raise AssertionError("Unexpected forward output shapes")
        if out.dtype != q.dtype or mx.dtype != torch.float32 or sm.dtype != torch.float32:
            raise AssertionError("Unexpected forward output dtypes")
        for row in (0, width - 1, seq - 1):
            sample = (out[0, row, 0, 0].item(), mx[0, 0, row, 0].item(), sm[0, 0, row, 0].item())
            if sample != (0, 0, min(row + 1, width)):
                raise AssertionError(f"Unexpected output/statistics at row {row}")
        if args.forward_only:
            return forward_live, None
        dy = zeros(q.shape)
        # The first query attends only to token zero. With zero inputs this
        # upstream gradient contributes exactly one to dv[0,0,0,0].
        dy[0, 0, 0, 0] = 1
        grads = run_sfag(q, k, ids, dy, out, mx, sm, qr, kr, scale)
        backward_live = live()
        if tuple(g.shape for g in grads) != (q.shape, k.shape, k.shape, qr.shape, kr.shape):
            raise AssertionError("Unexpected SFAG gradient shapes")
        if any(g.dtype != q.dtype for g in grads):
            raise AssertionError("Unexpected SFAG gradient dtypes")
        if [g[0, 0, 0, 0].item() for g in grads] != [0, 0, 1, 0, 0]:
            raise AssertionError("Unexpected sampled SFAG gradients")
        return forward_live, backward_live

    baseline = live()
    warm_released = baseline
    with torch.no_grad(), patch.object(sfa64_v3, "_launch_full_suffix", observed):
        for i in range(args.iterations + 1):
            suffix_rows.clear()
            torch.npu.reset_peak_memory_stats(device)
            try:
                forward_live, backward_live = step()
                gc.collect()
                released = live()
            except RuntimeError:
                emit(iteration=i, failed=True, peak_bytes=torch.npu.max_memory_allocated(device),
                     reserved_bytes=torch.npu.memory_reserved(device), cache=binding_caches())
                raise
            if i == 0:
                warm_released = released
            emit(iteration=i, warmup=(i == 0), suffix_rows=suffix_rows[0],
                 forward_live_bytes=forward_live, backward_ran=(backward_live is not None),
                 backward_live_bytes=backward_live,
                 released_bytes=released, peak_bytes=torch.npu.max_memory_allocated(device),
                 reserved_bytes=torch.npu.memory_reserved(device), cache=binding_caches(),
                 delta_since_start_bytes=released - baseline, delta_since_warmup_bytes=released - warm_released)


if __name__ == "__main__":
    main()
