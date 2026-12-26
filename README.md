<p align="center">
  <img src="assets/hero.gif" alt="KVBits: The 2KB Token" width="100%" />
</p>

<h1 align="center">KVBits: The 2KB Token</h1>

<p align="center">
  <strong>72× smaller LLM KV caches. Faster than <code>bf16</code> and 99.3% lossless.</strong><br />
  Up to 64 concurrent 32k contexts on a single 24 GB GPU.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.40502"><img src="https://img.shields.io/badge/arXiv-2612.40502-ff2d55.svg" alt="arXiv:2612.40502" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-111110.svg" alt="Paper PDF" /></a>
  <a href="https://github.com/hashgrid-labs/kvbits/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Codecs-v0.1.0-0a84ff.svg" alt="Pretrained Codecs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-66655f.svg" alt="License: MITNC-1.0" /></a>
</p>

---

Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B (36 layers), storing one token's keys and values in `bf16` takes **147 KB**, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B).

**KVBits** compresses all layers' keys and values of a token **64–72×** into a single shared **2 KB `int4` code** ($r = 4{,}096$ values). A fused Triton kernel attends to it *directly*, never unpacking keys or values back to `bf16`. Each layer reads only a 1,536-coordinate cyclic slice (`g=256` global + `b=1,280` local ring-buffer sector), cutting per-layer memory traffic **2.67× below `bf16`** with zero approximation.

---

## Headline Results (Single 24 GB NVIDIA L4)

### Long-Context Accuracy (Official 8-Task LongBench, 400 prompts/arm & 32k RULER)

| Model | Method | Cache / tok | LongBench Avg (% `bf16`) | 32k RULER |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-4B** | Exact `bf16` | 147,456 B (1×) | 57.31 (100%) | 87.5% |
| | StreamingLLM (4+444) | 2,064 B (71×) | 40.19 (70.1%) | — |
| | SnapKV (448 tok, orthog.) | 2,064 B (71×) | 54.87 (95.7%) | — |
| | KIVI-2 (`g=32, W=128`) | 27,648 B (5.3×) | 56.62 (98.8%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (72×)** | **56.92 (99.32%)** | **85.0% (100% NIAH)** |
| | **KVBits + SnapKV (50%)** | **1,024 B (144×)** | **56.95 (99.37%)** | — |
| **Llama-3.1-8B-Instruct** | Exact `bf16` | 131,072 B (1×) | 59.08 (100%) | 82.5% |
| | SnapKV (500 tok, orthog.) | 2,048 B (64×) | 57.24 (96.89%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (64×)** | **58.39 (98.83%)** | **85.0% (100% NIAH)** |

### 32k Batched Decode Throughput (CUDA Graph, Incl. Encode, 24 GB L4)

The paper's `bench-batch` numbers below time a fixed decode position with synthetic cache contents and amortized encoding. See [Sequential prefill and batched decode](#sequential-prefill-and-batched-decode) to measure the full process with tokenized prompts.

| Model | Exact `bf16` FlashDecoding | **KVBits (2 KB/tok)** | Speedup / Capacity |
| :--- | :--- | :--- | :--- |
| **Qwen3-4B** | `B=1`: 18.6 tok/s · `B=3` max: 33.1 tok/s (22.3 GB) · `B=4` OOM | `B=1`: **20.2 tok/s** · `B=3`: **37.4 tok/s** · **`B=64`: 66.6 tok/s (19.0 GB)** | **1.09–1.13×** matched · **2.01×** peak · **21× batch (2.05M tok)** |
| **Llama-3.1-8B** | `B=1` max: 13.0 tok/s (20.4 GB) · `B=2` OOM | `B=1`: **13.6 tok/s** · **`B=32`: 68.2 tok/s (21.9 GB)** | **1.05×** matched · **5.25×** peak · **32× batch (1.02M tok)** |

Attending directly in code space is **7.9–9.0× faster** than reconstructing `K`/`V` per layer at the exact same 2 KB/token footprint.

---

## Installation

```bash
pip install -e .
# Optional (for LongBench / RULER / dataset loading):
pip install -e ".[eval]"
```

CUDA decoding requires Triton. Generation and the serial benchmark also support PyTorch on Apple Silicon (`--device mps`) and CPU (`--device cpu`). The serial prefill tests use PyTorch 2.8 and Transformers 4.57.3.

---

## Pretrained Codecs ([Release v0.1.0](https://github.com/hashgrid-labs/kvbits/releases/tag/v0.1.0))

Self-contained folded runtime codecs (`r=4096`, `r_layer=1536`, `g=256`, cyclic sector, 3,600-step KL healing, frozen base model weights):

| Base Model | Compression | Codec Size | LongBench (% `bf16`) | Download |
| :--- | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3-4B` | 72× raw (2 KB/tok) | 453.8 MB | 56.92 (99.32%) | [`kvbits_qwen3-4b_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-4b_sector1536_r4096_folded.pt) |
| `meta-llama/Llama-3.1-8B-Instruct` | 64× raw (2 KB/tok) | 403.4 MB | 58.39 (98.83%) | [`kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt) |

```bash
curl -LO https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-4b_sector1536_r4096_folded.pt
```

## Qwen3-4B on Apple Silicon

Run from the repository root in native macOS Python. For a fresh install, download the model and the corresponding folded codec once.

```bash
python3.12 -m venv cache/mac/venv
source cache/mac/venv/bin/activate
python -m pip install -e . torch==2.8.0 transformers==4.57.3 numpy==2.2.6
base="$HOME/kvbits-downloads"
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir "$base/Qwen/Qwen3-4B"
codec=kvbits_qwen3-4b_sector1536_r4096_folded.pt
curl -fL "https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/$codec" -o "$base/$codec"
echo "9447fac35b192c04014261d25ac951dbc471a3a5ea7b0066284a441cff0f7465  $base/$codec" | shasum -a 256 -c -
```

The launcher uses local files, disables MPS fallback to CPU and runs one job per invocation. It releases the model on exit.

```bash
./scripts/qwen3-mac --prompt "Explain how a KV cache works." --max-new-tokens 96
./scripts/qwen3-mac --prompt-file my-question.txt
./scripts/qwen3-mac bench-serial --verify-rows 2 --output cache/mac/serial.json
```

The benchmark defaults in this launcher are two 512-token windows from this README and 18 output tokens per row. Override them with `--text-file`, `--batch-size`, `--ctx` and `--new-tokens`. The launcher limits the PyTorch MPS allocator to the smaller of 17 decimal GB and Metal's recommended working set. Set `KVBITS_MPS_MEMORY_GB` to change the 17 GB limit. Other processes and CPU memory count separately. MPS memory figures in the report are snapshots at phase boundaries.

The model uses bf16 weights. The first four and latest 128 positions keep exact keys and values. The reported compressed count covers the positions between them. To exercise compressed attention, use a prompt longer than 132 tokens and generate at least two tokens.

Prefill uses tiled causal attention. Decode reads the packed 2,048-byte codes on the GPU and expands each layer's slice into temporary floating-point tensors without reconstructing the full KV history. The model advances all requests together. Attention groups rows into smaller batches as context length grows to bound temporary memory. The CUDA-only fused Triton kernel and its performance results do not apply to this MPS path.

---

## Drop-In Hugging Face Usage

`kvbits.KVBitsCache` plugs directly into `transformers` `model.generate()` with zero model patching:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kvbits

kvbits.register_attention()
codec = kvbits.Codec.load("kvbits_qwen3-4b_sector1536_r4096_folded.pt", device="cuda")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="kvbits"
).cuda().eval()

ids = tok("Explain rotary positional embeddings in three sentences.", return_tensors="pt").input_ids.cuda()
cache = kvbits.KVBitsCache(codec, max_len=32768)
out = model.generate(ids, max_new_tokens=128, do_sample=False, past_key_values=cache)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

## Sequential prefill and batched decode

Use the model and folded codec above with a batch of equal-length, unpadded token IDs. Each prompt must exceed the codec's exact window plus sink tokens (132 tokens for the released codecs). Each forward pass writes one row of the final cache. Only one prompt's encoding accumulator is live at a time.

```python
# input_ids and attention_mask have shape [batch, prompt_length].
cache, first = kvbits.serial_prefill(
    model, codec, input_ids.cuda(), output_tokens=64, attention_mask=attention_mask
)
generated = kvbits.greedy_decode(model, cache, first, output_tokens=64)
print(tok.batch_decode(generated, skip_special_tokens=True))
```

The first token comes from each prompt's final logits. The fixed-length greedy loop then advances every row together for 63 more steps, including the normal 16-token cache flushes. It deliberately continues past EOS for benchmarking. Group prompts by length before calling it. The cache uses a shared position and does not support padded rows or dynamic request admission.

### Measure 64 × 32,000 tokens on a single GPU

Run from the directory containing the [Qwen codec](#pretrained-codecs-release-v010). The default corpus is WikiText-2 validation. The command selects evenly spaced, possibly overlapping text windows, with independent cache storage for every row. Use `--text-file corpus.txt` for your own UTF-8 corpus. A corpus of at least `batch_size × ctx` tokens gives non-overlapping windows.

```bash
pip install -e ".[eval]" "transformers==4.57.3"
kvbits bench-serial --model Qwen/Qwen3-4B \
  --codec kvbits_qwen3-4b_sector1536_r4096_folded.pt \
  --batch-size 64 --ctx 32000 --new-tokens 64 \
  --verify-rows 3 --output serial-64x32000.json
```

The JSON report separates total prefill time, aggregate and per-request decode rates, and output throughput including prefill. Each CUDA phase records allocated and peak allocated/reserved memory in decimal GB. Timings include eager execution and any first-use kernel compilation. They exclude loading, tokenization and writing the report. The output path is optional, and the command always prints JSON to stdout.

After timing, `--verify-rows 3` runs the first, middle and last prompts independently and reports exact greedy token agreement for each. Use `--verify-rows 64` to check every row, or omit the option to skip verification. Batch-dependent floating-point rounding can affect greedy choices.

---

## Training, Folding & Reproducing Paper Results

All LLM weights remain **100% frozen**. Training the lightweight linear encoder and decoder offline by self-distilled KL healing takes **3.9–6.4 hours on a single 24 GB L4**.

```bash
# 1. Train cyclic-sector 2KB codec (3,600 steps: 1,200 @ lr=2e-3 + 2,400 @ lr=5e-4)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536 --steps 1200 --lr 2e-3 --seq-len 4096 --repeat 1024 \
  --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536_long --resume sector1536 --steps 2400 --lr 5e-4 --seq-len 4096 \
  --repeat 1024 --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

# 2. Fold whitening matrices + scales into a single runtime codec file
kvbits fold --model Qwen/Qwen3-4B --pair sector1536_long

# 3. Generate from CLI
kvbits generate --model Qwen/Qwen3-4B --codec kvbits_qwen3-4b_sector1536_r4096_folded.pt \
  --prompt "Summarize this document."

# 4. Evaluate LongBench (exact bf16, KVBits, SnapKV, or composed KVBits+SnapKV)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits --pair sector1536_long --n 50
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits_snapkv --pair sector1536_long --keep-ratio 0.5 --n 50

# 5. Evaluate 32k RULER & 32k batched serving throughput
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-ruler --pair sector1536_long --ctx 32000 --trials 10
KVBITS_MODEL=Qwen/Qwen3-4B kvbits bench-batch --pair sector1536_long --S 32000 --batches 1,2,3,4,8,16,32,64
```

For `meta-llama/Llama-3.1-8B-Instruct`, use `--seq-len 2048 --repeat 512` (and `--max-prompt 24000` on LongBench to keep `bf16` prefill activations within 24 GB).

### Tests

```bash
python3 tests/test_cache.py           # Folded codec, serial prefill and batched decode parity on CPU
python3 -m pytest -q tests/test_mps.py  # Metal prefill and packed decode on Apple Silicon
python3 tests/test_decode_kernel.py   # Triton kernel vs fp32 reference across open + cyclic wrapping layers
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `kvbits/` | Installable Python package (`cache.py`, `decode_kernel.py`, `cli.py`, `heal.py`, `codes.py`, `calib.py`, `shared.py`, `common.py`) |
| `scripts/` | Paper evaluation and serving benchmarks (`eval_longbench.py`, `eval_suite.py`, `bench_batch.py`, `bench_decode.py`, `genrun.py`) |
| `tests/` | Unit tests for folded codec, batched Hugging Face cache, and Triton decode kernels |
| `assets/` | Hero animation (`hero.gif`) |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`), compiled paper (`main.pdf`), and arXiv bundle (`arxiv_2kb_token.tar.gz`) |
| `results/` | Raw JSON evaluation and benchmark outputs for every table and figure in the paper |

---

## Citation

```bibtex
@article{bicsi2026kvbits,
  title         = {The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache},
  author        = {Lucian Bicsi},
  journal       = {arXiv preprint arXiv:2612.40502},
  year          = {2026},
  eprint        = {2612.40502},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.40502}
}
```

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE).
