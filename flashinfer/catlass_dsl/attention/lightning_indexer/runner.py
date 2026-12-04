"""Allocate scratch on the caller's device and write the framework-owned output."""

from flashinfer import config


def run(query, key, weights, indices):
    import torch

    if config.jit_disabled():
        raise RuntimeError("LightningIndexer requires CATLASS DSL JIT")
    try:
        from .kernels import run as kernel
    except ModuleNotFoundError as exc:
        if exc.name != "catlass":
            raise
        raise RuntimeError("Install the catlass-dsl extra to run LightningIndexer") from exc
    with torch.npu.device(query.device):
        if query.ndim == 3:
            result, _ = kernel(query, key, weights, [query.shape[0]], [key.shape[0]], layout=1)
        else:
            result, _ = kernel(query, key, weights)
        indices.copy_(result)
