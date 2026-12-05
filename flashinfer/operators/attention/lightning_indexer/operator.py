"""Single-sequence dense LightningIndexer, returning causal TopK key indices."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

from .validated import device_sku


def infer(arguments, layouts):
    q, k, w = (arguments[name] for name in ("query", "key", "weights"))
    if len(q.shape) not in (3, 4) or len(k.shape) != len(q.shape):
        raise ValueError("query and key must both use BSND or TND")
    if len(q.shape) == 4 and (q.shape[0] != 1 or k.shape[0] != 1):
        raise ValueError("BSND requires batch size one")
    if q.shape[-2:] != (32, 128) or k.shape[-2:] != (1, 128) or w.shape != q.shape[:-1]:
        raise ValueError("expected 32 query heads, one key head, D=128 and per-query-head weights")
    dtype = str(q.dtype).removeprefix("torch.")
    if dtype not in ("float16", "bfloat16") or any(t.dtype != q.dtype or t.device != q.device for t in (k, w)):
        raise ValueError("query, key and weights must share device and FP16/BF16 dtype")
    if arguments["sparse_count"] != 2048:
        raise ValueError("this implementation supports sparse_count=2048")
    if layouts and any(v != "ND" for v in layouts.values()):
        raise ValueError("LightningIndexer requires ND storage")
    s1, s2 = q.shape[-3], k.shape[-3]
    admitted = 8192 <= s1 <= 65536 and 16384 <= s2 <= 1048576 and device_sku(q.device) == "Ascend950DT"
    return Invocation(
        (q, k, w), (OutputSpec((*q.shape[:-2], 1, 2048), "int32", q.device),), {},
        InferenceSpec(compute_dtype=dtype, accumulator_dtype="float32", causal=True),
        specializations=(("li_validated_case", "yes" if admitted else "no"),),
    )


OPERATOR = OperatorDefinition(
    name="lightning_indexer", domain="attention", op="attention.lightning_indexer",
    schema="(Tensor query, Tensor key, Tensor weights, *, int sparse_count=2048) -> Tensor",
    output_names=("indices",), infer=infer,
    description="Right-aligned causal TopK of the head-weighted sum of ReLU(QK). "
                "Returns unordered sequence-relative key indices with -1 for missing slots.",
)
