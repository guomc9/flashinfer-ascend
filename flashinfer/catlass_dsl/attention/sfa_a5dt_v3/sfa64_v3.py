"""Model-specialized, prepared Ascend 950DT SFA."""

import catlass.tla as tla
from .sfa64_v2 import _PagedOrPhysicalSFA, PreparedSFA as _V2Prepared
from .sfa_row_order import order_sfa_rows
from .map_compact import map_sfa_rows_compact
from .bucket_v3 import bucket_rows

if not hasattr(tla.arch, "warp_reduce_sync"):
    from .order_220 import map_rows_220 as map_sfa_rows_compact, bucket_rows_220 as bucket_rows


@tla.kernel
def sfa64_model_v3(
    output: tla.Tensor,
    query: tla.Tensor,
    key: tla.Tensor,
    indices: tla.Tensor,
    qr: tla.Tensor,
    kr: tla.Tensor,
    workspace: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    unused_f32: tla.Tensor,
    scale: tla.Float32,
    group_queries: tla.Constexpr[int],
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
    physical: tla.Constexpr[bool],
    stride: tla.Constexpr[int],
    tick_limit: tla.Constexpr[int],
):
    layout = "PHYSICAL" if physical else "PA_BSND"
    kernel = _PagedOrPhysicalSFA(
        64,
        2048,
        1,
        group_queries,
        tla.BFloat16,
        False,
        False,
        64,
        batch * seq,
        batch,
        "BSND",
        layout,
        3,
        True,
        seq,
        128,
        pages,
        pages * 128,
        False,
        True,
        stride,
        tick_limit,
    )
    kernel(
        output,
        query,
        key,
        indices,
        qr,
        kr,
        unused_f32,
        unused_f32,
        unused_f32,
        workspace,
        table,
        used,
        used,
        used,
        used,
        scale,
    )


class PreparedSFA(_V2Prepared):
    def _attention_constants(self, group_queries, batch, seq, pages):
        base = super()._attention_constants(group_queries, batch, seq, pages)
        capacity = pages * 128
        groups = (batch * seq + group_queries - 1) // group_queries
        stride = groups if capacity < seq + 2048 else 1
        ticks = 0
        if stride > 1 and seq % stride == 0:
            # Last lane has the highest visible count in each query stripe.
            # Every empty query still launches one task to clear its output.
            for end in range(stride, seq + 1, stride):
                visible = min(2048, max(0, capacity - seq + end))
                ticks += max(1, (visible + 127) // 128)
            ticks *= batch
        return (*base, stride, ticks)

    attention_kernel = staticmethod(sfa64_model_v3)

    def _auto_mode(self, batch, seq, pages):
        if self.preprocess != "catlass":
            return super()._auto_mode(batch, seq, pages)
        capacity = pages * 128
        if capacity <= 1024:
            return "input"
        if capacity < 1048576 or self.tensors[1].shape[0] * 128 <= 1048576:
            return "mapped"
        if self.tensors[1].shape[0] * 128 > (1 << 24):
            return "physical"
        return "bucketed"

    @property
    def order_kernel(self):
        if self.mode == "mapped":
            return map_sfa_rows_compact
        if self.mode == "bucketed":
            return bucket_rows
        return order_sfa_rows


def prepare(*args, **kwargs):
    return PreparedSFA(*args, **kwargs)


def run(*args, **kwargs):
    return prepare(*args, **kwargs).run()
