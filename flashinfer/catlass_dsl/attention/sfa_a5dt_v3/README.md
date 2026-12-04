# Sparse Flash Attention on Ascend950DT

`sparse_flash_attention` accepts the Flash Lab 0.2.8 forward signature and returns
`(attention_out, softmax_max, softmax_sum)`. With Flash Lab 0.2.8 installed,
the source checkout exposes the same function at
`flashinfer.catlass_dsl.attention.sfa_a5dt_v3.sparse_flash_attention`.

| Query and KV | Implementation |
| --- | --- |
| BSND query, continuous BSND KV | Flash Lab 0.2.8 |
| Packed TND query and KV | Flash Lab 0.2.8 |
| BSND query, PA_BSND KV matching the specialization below | V3 |
| Other calls, including TND query over paged KV | Flash Lab 0.2.8, with its original validation and output contract |

V3 uses BF16, 64 query heads, one shared K/V head of width 512, separate
64-dimensional RoPE, page size 128, sparse block size 1 and top-k 2048.
It requires right-aligned causal MLA, a page table and actual KV lengths,
with no sinks, explicit query lengths or softmax statistics. The one-shot
call binds the current inputs and stream. The existing `prepare` and `run`
entry points remain available for direct use with the paged specialization.

To keep the model's existing `flash_lab_dsl` imports, build from the original
0.2.8 wheel in a source checkout and install the result on the training host.

```bash
python flashinfer/catlass_dsl/attention/sfa_a5dt_v3/build_flash_lab_wheel.py \
  /path/to/flash_lab_dsl-0.2.8-py3-none-any.whl --out-dir dist
python -m pip install --no-deps --force-reinstall \
  dist/flash_lab_dsl-0.2.8-1sfav3pr24-py3-none-any.whl
```

The wheel packages the V3 sources from this checkout. The continuous path,
including training softmax statistics, calls the original 0.2.8 forward.
