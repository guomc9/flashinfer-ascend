"""Exercise the public route and independently calculate causal score selections."""

import pytest


@pytest.mark.parametrize("dtype,packed", [("float16", False), ("bfloat16", True)])
def test_lightning_indexer_topk(dtype, packed, monkeypatch):
    import torch
    import torch_npu
    import flashinfer

    generator = torch.Generator().manual_seed(42)
    q, k, w = (torch.randn(shape, dtype=getattr(torch, dtype), generator=generator)
               for shape in ((1024, 32, 128), (4096, 1, 128), (1024, 32)))
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        inputs = tuple(torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2)
                       for x in (q, k, w))
        result = flashinfer.lightning_indexer(*inputs, backend="catlass_dsl")
        supplied = torch_npu.npu_format_cast(torch.full_like(result, -2), 2)
        def unexpected_host_wait(*args, **kwargs):
            pytest.fail("LightningIndexer attempted a host readback or device synchronization")

        # Use the warmed path to exclude one-time JIT initialization.
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
            m.setattr(torch.npu, "synchronize", unexpected_host_wait)
            returned = flashinfer.lightning_indexer(*inputs, out=supplied, backend="catlass_dsl")
        assert returned is supplied
        snapshot = (result.clone(), supplied.clone())
    torch.npu.current_stream().wait_stream(stream)
    actual, out = (t.cpu() for t in snapshot)
    torch.testing.assert_close(out, actual, atol=0, rtol=0)
    assert actual.dtype == torch.int32
    assert actual.shape == (*inputs[0].shape[:-2], 1, 2048)
    for row in (0, 511, 1023):
        visible = len(k) - len(q) + row + 1
        scores = ((q[row].float() @ k[:visible, 0].float().T).relu() * w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(actual.reshape(-1, 2048)[row].sort().values, expected)

@pytest.mark.parametrize("packed", [False, True])
def test_lightning_indexer_contract_and_dispatch(packed):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer.operator import infer
    from flashinfer.runtime import HardwareSignature, dispatch
    from tests.inventory.lightning_indexer_catlass_dsl import KERNELS

    prefix = () if packed else (1,)
    def tensor(shape):
        return SimpleNamespace(dtype="float16", device="npu:0", shape=prefix + shape)
    args = dict(query=tensor((1024, 32, 128)), key=tensor((4096, 1, 128)),
                weights=tensor((1024, 32)), sparse_count=2048)
    result = infer(args, None)
    assert result.outputs[0].shape == prefix + (1024, 1, 2048)
    assert result.outputs[0].dtype == "int32"
    (expected,) = KERNELS
    chosen = dispatch(expected.smoke_signature, HardwareSignature("Ascend950", 32), backend="catlass_dsl")
    assert chosen.kernel_id == expected.kernel_id
    with pytest.raises(ValueError, match="sparse_count"):
        infer(dict(args, sparse_count=0), None)

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("packed,dtype", [(False, "bfloat16"), (True, "float16")])
def test_lightning_indexer_16k_workspace(packed, dtype):
    import flashinfer
    import torch
    import torch_npu

    n = 16384
    generator = torch.Generator().manual_seed(281)
    q, k, w = (torch.randn(shape, generator=generator, dtype=getattr(torch, dtype))
               for shape in ((n, 32, 128), (n, 1, 128), (n, 32)))
    # Force exact ties and a zero-weight row beyond the all-visible prefix.
    w[2304].zero_()
    k[1::2] = k[::2].clone()
    inputs = [torch_npu.npu_format_cast((x if packed else x.unsqueeze(0)).npu(), 2)
              for x in (q, k, w)]
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    result = flashinfer.lightning_indexer(*inputs, backend="catlass_dsl")
    torch.npu.synchronize()
    # Includes the 128 MiB index output. The previous score allocation alone was 1 GiB.
    assert torch.npu.max_memory_allocated() - baseline < 200_000_000
    result = result.view(n, 2048)
    for row in (2048, 2304, 4095, 4096, 8191, 8192, 12287, 12288, n - 1):
        scores = ((q[row].float() @ k[:row + 1, 0].float().T).relu() *
                  w[row, :, None].float()).sum(0)
        expected = scores.argsort(descending=True, stable=True)[:2048].int().sort().values
        torch.testing.assert_close(result[row].cpu().sort().values, expected, rtol=0, atol=0)
