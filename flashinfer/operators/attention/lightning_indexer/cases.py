"""Numerical fixtures for the all-visible branch in both dense layouts."""

CASE_PARAMETERS = (dict(dtype="float16", packed=False), dict(dtype="bfloat16", packed=True))
TOLERANCES = ((0, 0),)


def sample(torch, torch_npu, *, dtype, packed):
    prefix = () if packed else (1,)
    shape = (*prefix, 1024)
    dtype = getattr(torch, dtype)
    q = torch.zeros((*shape, 32, 128), dtype=dtype)
    k = torch.zeros((*shape, 1, 128), dtype=dtype)
    w = torch.ones((*shape, 32), dtype=dtype)
    keys = torch.arange(2048, dtype=torch.int32)
    visible = keys.expand(1024, -1).masked_fill(keys > torch.arange(1024)[:, None], -1)
    return tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, w)), {}, visible.reshape(*shape, 1, 2048)
