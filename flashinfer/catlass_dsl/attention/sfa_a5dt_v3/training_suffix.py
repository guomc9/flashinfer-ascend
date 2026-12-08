"""Flash Lab full-tile suffix for 16K BSND training."""

import warnings

import torch


def _launch_full_suffix(query, key, indices, query_rope, key_rope, output, maxima, sums, scale, cores):
    """Write eligible full top-k rows directly into the shared output buffers."""
    seq = query.shape[1]
    width = indices.shape[-1]
    suffix = ((seq - (width - 1)) // cores) * cores
    start = seq - suffix
    if scale <= 0 or start <= 0 or suffix < width:
        return seq

    # Flash Lab is optional for the source checkout. Its full-tile executor is
    # already included when the model uses the integration wheel.
    try:
        from flash_lab_dsl.operators._sparse_forward import _smla_launch
    except ModuleNotFoundError as error:
        if error.name != "flash_lab_dsl":
            raise
        return seq
    # The stock 0.2.8 launcher caches suffix views and retains their whole
    # 16K storages. Its integration build keeps those bindings local instead.
    if hasattr(_smla_launch, "_BINDING_CACHE") and not getattr(_smla_launch, "_SFA_BINDINGS_LAUNCH_LOCAL", False):
        warnings.warn(
            "Flash Lab retains activation bindings; using native BSND for the 16K forward. "
            "Install the updated Flash Lab integration wheel to enable the full-tile suffix.",
            RuntimeWarning, stacklevel=2,
        )
        return seq

    from flash_lab_dsl.operators._sparse_forward._full_kv_launch import launch_full, whole_sparse_rows

    rows = indices.view(seq, width)[start:]
    if not whole_sparse_rows(rows, start + 1, 1, seq):
        return seq

    content = key.view(seq, 512)
    rotary = key_rope.view(seq, 64)
    packed = torch.cat((content, rotary), dim=-1)
    launch_full(
        query[:, start:].view(-1, 512), content, packed, rows,
        _smla_launch._i32_cached([0, suffix], query.device), _smla_launch._i32_cached([0, seq], query.device),
        maxima.flatten(), output[:, start:].view(-1, 512), maxima[2*start:].flatten(),
        scale, 0, True, False,
        rotary=(query_rope[:, start:].view(-1, 64), rotary, rotary),
        sums=sums[2*start:].flatten(),
    )
    return start
