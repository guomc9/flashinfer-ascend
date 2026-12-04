# SMLAG on Ascend 950DT

Model-specialized sparse flash MLA backward implemented with CATLASS DSL.
The package is imported explicitly and does not register a general FlashInfer operator.

```python
from flashinfer.catlass_dsl.attention.smlag_a5dt import run_smlag

grads = run_smlag(
    query, d_out, out, lse, original_kv, compressed_kv,
    compressed_sparse_indices, scale,
    query_rope, original_key_rope, compressed_key_rope,
)
```

The three RoPE arguments are optional together. Without them the entry returns
`dQ`, `dOriginalKV`, `dCompressedKV`, two empty outputs and compressed-token
norms. Supplying all three appends their gradients.

The model path uses BSND BF16 tensors with `B=1`, 64 query heads, one head per
KV bank, `D=512`, `TopK=2048`, compression ratio 4, a 128-token original-KV
sliding window and causal compressed selection. Other layouts, compression
ratios and TND/generalized SMLA variants are outside this package.

The implementation requires an Ascend 950 device, TorchNPU and
`ascend-catlass-dsl`. The source implementation targets version 2.2.0.
