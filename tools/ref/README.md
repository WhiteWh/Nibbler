# tools/ref - Python references

Independent numpy programs written from the specs, to test the engine against. Run them with
`<basalt>\.venv\Scripts\python.exe -I` (numpy only; no GPU).

| File | What |
| --- | --- |
| `tokenizer_ref.py` | tokenizer reference (spec 09, part A), checked against `tests/golden/basalt/tokenize*.json` |
| `forward_ref.py` | the text model, token ids to per-layer streams and logits (specs 01-07), milestone M1 |
| `drafter_ref.py` | the DFlash 2 drafter (spec 08 section 4: commit, block, candidates, selector, walk), milestone M5 |
| `forward_ref_fn.py` | `forward_ref.py` with every size from `config.json`, for Qwen3.8-Flash-Next; local and Hugging Face checkpoints |

## forward_ref.py

The exact reference of Qwen4-35B-A3B as text model, written from `docs/spec/01..07` only. It reads the original
checkpoint (`<models>\RadixArk-Qwen4-35B-A3B-NVFP4`) through read-only memory maps, at the
offsets of `docs/spec/tensors-main.tsv` (checked against each file's own safetensors header on first use), and
touches only what a step needs: one embedding row and 16 n-gram rows per token, the layer's dense weights, the
routed experts the tokens chose.

### Arithmetic (the definition)

- Every stored value is float32. Every operation of a spec step is evaluated in float64 from float32 inputs and
  rounded to float32 once: matrix products and other sums, norms, softmax, exp, sigmoid, silu.
- Weights exactly as stored: BF16 to float64; NVFP4 experts decoded exactly (E2M1 code x E4M3 block scale, exact in
  float64; `weight_scale_2` multiplies the float64 sum); the FP8 n-gram table as E4M3 x `weight_scale` (exact in
  float32, the "exact reading" of spec 05 4.6).
- Routed experts take the unrounded activations (A16 of design A8; `input_scale` is not used).
- Rotary angles exact: float64 `p * 1e7^(-i/32)`, cos and sin rounded to float32.
- Ties: router top-8 and indexer top-512 to the lower index, argmax to the lower token id.
- Rows: the recurrent parts (Gated DeltaNet state, attention over earlier cells with selection above 2,051 tokens,
  the n-gram convolution) run token by token in order: the decode form, never the chunk form. Products with weights
  are batched over the rows of a layer; that changes only the order of float64 sums, so a row's float32 result does
  not depend on its neighbours except for rare one-ulp double roundings. Sequences run layer by layer, each weight
  converted once per layer and pass, from empty state.

What this is not: not the PyTorch model's BF16 arithmetic (spec 01 4.8: that moves decided positions by about
0.01 nats and undecided ones by 0.14), not the engine's rounding of activations at product inputs (design A1),
which `--emulate-a1` reproduces for one measurement.

### Commands

| Command | What | Time on this machine |
| --- | --- | --- |
| `selftest` | test vectors of specs 01 4.9, 02 4.9, 03 4.14, 04 4.7, 05 4.7, 06 4.6 against the blocks; exit 0/1 | ~3 s (warm file cache) |
| `run 760,6511,314,9338,369` | top-10 next tokens after a list of ids | ~14 s for 5 ids (weight conversion dominates; ~0.16 s per extra row) |
| `fixtures` | writes `tests/forward/fixtures/*.safetensors` (one-off) | ~28 s (51 rows) |
| `golden [case ...]` | teacher-forced run of golden files, top-1 at safe steps and log-probabilities against Basalt; exit 0 when every safe step agrees | ~210 s for the 5 default cases (1,328 rows, one-off); one short case ~20 s |
| `spec410` | the prompts of spec 01 section 4.10, against its numbers, Basalt's stored top-20 and the stored float64 forward (data files in `<ref>\scratch\01-forward\`, read if present) | ~27 s (68 rows) |
| `spread` | compares the fixtures with their `--emulate-a1` versions (`*_a1.safetensors`, not kept in the repo) | seconds |

### Fixtures (`tests/forward/fixtures/`)

Each file is a valid safetensors file (u64 header length, JSON header, raw little-endian data), so the engine's
own safetensors reader can open it. `__metadata__` describes the contents in words.

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `token_ids` | I32 [T] | the whole prompt |
| `positions` | I32 [8] | the 8 dumped positions (0-based) |
| `streams` | F32 [8, 41, 8192] | residual streams: index 0 = the four embedding copies before layer 0, index l+1 = after layer l (both writes done; layer 1 includes the PLE term); flat index `c * 2048 + d` |
| `experts`, `expert_weights` | I32 / F32 [8, 40, 8] | routed experts in rank order and their renormalised weights |
| `inject` | F32 [8, 40, 2, 4] | injection weights of the attention read and of the MLP read |
| `h` | F32 [8, 2048] | final mixer output |
| `logits` | F32 [8, 248320] | `lm_head @ h` |

| File | Prompt | Positions |
| --- | --- | --- |
| `ple_example.safetensors` | the 9 ids of spec 06 4.6 (`<\|im_start\|>user\nHello world!<\|endoftext\|>Hello world`): n-gram cut at 248044 | 1..8 |
| `chat10.safetensors` | `tests/golden/basalt/chat/10_chat_format.json`: its 35 prompt ids and the first 7 written ids | 34..41: their logits predict written tokens 0..7, all safe steps of that golden |

### Results (2026-12-08)

- `selftest`: 67 checks pass.
- `spec410`: every probability and KL of spec 01 4.10 reproduced to its printed digits; against the stored float64
  forward, R after layer 39 rel. L2 <= 8.3e-7, logits max difference <= 5.3e-6.
- `golden` (chat/01, 03, 08, 10, copy/01): top-1 equal at 591 of 593 safe steps; both differences in chat/01
  (steps 7 and 35, our margins 0.19 and 1.35 nats), a prose continuation where Basalt's log-probabilities differ from
  ours broadly (largest 1.70 nats at a safe step; mean KL over its top-20 0.12). The other cases: largest difference
  0.026 nats; copy/01 reproduces all 439 greedy steps.
- `spread` (`--emulate-a1`): top-1 equal 16/16, but streams up to rel. L2 0.35 and logits up to 3.3 apart: in layer 10
  one earlier token's routing flips and GDN and attention carry that to later rows. Bounds of rel. L2 1e-2 / logits
  0.05 against this reference do not hold for an engine with A1 rounding.

## forward_ref_fn.py (Flash-Next)

The same reference with no Qwen4 size left in it: hidden size, layers and layer types, heads, GDN key and value
heads, experts and top-k, the indexer budget, rotary width and theta, the n-gram table (rows per shard and row width
from the shard's shape; hash multipliers, head sizes and offsets from their tensors) all come from `config.json` and
the tensor shapes, which are checked against each other before the first token. The arithmetic and the order of every
float64 sum are `forward_ref.py`'s; the number helpers (`r32`, `decode_qs`, `E4M3`, `bf16_to_f64`, ...), the product,
the hyper-connection write and the NVFP4 expert are imported from it. The PLE gate divides by `sqrt(hidden_size)`
(spec 06, configuration table: `hidden_size` gives "gate scale 1/sqrt(2048)"). The n-gram `weight_scale` is read as
stored: F32 in Qwen4, BF16 in Flash-Next (0.00019931793212890625).

Qwen3.8-Flash-Next (`nvidia/Qwen3.8-Flash-Next-NVFP4`) against Qwen4: hidden 2560 (streams 4 x 2560), 48 layers (12
attention, every 4th), 512 experts top-10 of width 640, shared expert 640, `hc_lowrank` 320, 24 query heads on 2 KV
heads (head h reads KV head h // 12), 48 GDN value heads on 16 key heads (h // 3), n-gram table 128 x [2500012, 160]
(16 heads x 160 = 2560), `max_position_embeddings` 262144. Also new in its config, without effect on this reference:
`norm_topk_prob: true` (Qwen4's class default), `number_of_conv_states: 3` (= `ngram_size`, refused otherwise), an
FP8 MTP layer (not used). The tokenizer is Qwen4's: Flash-Next's `tokenizer.json` has the same 248,044 tokens (byte
for byte against `tiktoken.model`), merges, split pattern and specials; it only adds an NFC normalizer.

Checkpoints, both with `forward_ref.Checkpoint`'s interface (`dir`, `t`, `raw`, `w`):

- `LocalCheckpoint(dir)`: the table from the safetensors headers of the folder's files (no tsv), memory maps.
- `HFCheckpoint(repo, revision)`: the commit is pinned from the Hugging Face API; the table from the remote headers
  (HTTP Range); each tensor fetched on first use and cached one file per tensor under
  `$NIBBLER_REF_CACHE/<repo>/<commit>/` (default `~/.cache/nibbler-ref`); neighbouring tensors in one request, big ones over 8
  connections, the next layer fetched while this one computes. The token embedding and the 128 n-gram shards are
  read row by row. Above 25 GB the oldest routed experts are evicted.

| Command | What | Time on this machine |
| --- | --- | --- |
| `compare --model-dir <Qwen4 checkpoint> IDS` | `forward_ref.Model` and this one on a local Qwen4 checkpoint: logits and final h bitwise equal, top-10 equal; exit 0/1 | 19 ids: 29 s + 14 s |
| `run --text "..." [--text "..."]` | Flash-Next from Hugging Face: top-10 next tokens per prompt, bytes downloaded | cold: 20 min, 20.7 GB for 19 rows; warm: 50 s for 5 rows |
| `run --model-dir DIR IDS` | the same on a local checkpoint | |

Run it under a memory limit: `systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 python -I ...`
(peak RSS 3.7 GB for Flash-Next, mostly mapped cache files). Without the `regex` module `--text` takes ASCII only.

Results (2026-12-20):

- Qwen4 (NVIDIA's stock checkpoint): 19 ids (a Python docstring prompt) and 5 ids (`The capital of France is`):
  logits bitwise equal at every position; ' Paris' -1.115.
- Flash-Next, one forward over three prompts (commit fc694b54): `The capital of France is` -> ' Paris' -0.812
  ('\n\n' -2.440, ' a' -3.158, ' London' -3.371); `def add(a, b):\n    return` -> ' a' -0.057 (' (' -4.061);
  `The opposite of hot is` -> ' cold' -0.904 ('\n\n' -2.429). The France prompt alone (warm cache) gives the same
  log-probabilities.

## drafter_ref.py

Written from spec 08 only; the target's taps (`mixed` of the attention read of layers 20, 24, 28, 32, 36) come from
`forward_ref.py` (a `Model` subclass that saves them). Two arithmetics: `exact` (float64, spec 08's definition) and
`--engine` (the rounding points of `src/kern/draft`, README "Arithmetic"; the GPU is compared with this mode).

| Command | What | Time on this machine |
| --- | --- | --- |
| `selftest` | spec 08 4.11 vectors (32 checks); exit 0/1 | ~3 s |
| `taps [case ...]` | taps and the target's first choice per reply step of golden cases, cached as npz in `<ref>\scratch\m5-drafter\` (default: chat/03_code_python, chat/01_prose_story, copy/03_code_python) | ~213 s for 4 cases (1,279 rows, one-off) |
| `accept [--engine] [case ...]` | on the cached taps: a block at every reply position, drafts kept per block of 7 (equal to the recorded reply), per-slot shares, the loop of spec 08 4.7 (AL = tokens per round), kept against the target's own first choice, mean q | 6-47 s per case |
| `fixture` | writes `tests/kern/draft/data/draft_cases.bin` (engine mode, 11 MB; needs the cached taps of chat/03_code_python) | one-off |

### Results (2026-12-08)

- `selftest`: 32/32. (r+z) after layer 4 and h of row 7 are checked to 5e-5 instead of the printed digits: 4.11 was
  computed with numpy's float32 `pow` for theta (18 of 64 values 1 ulp from f32(1e7^(-d/64)) rounded from double);
  with that table they match.
- Taps of raw/03 equal the cross pass's independent float64 taps to rel. L2 1.2e-5.
- Acceptance, greedy, token match; exact and engine mode give the same numbers:

| Case | drafts kept per block of 7 | against the target's own choice | loop AL | slot 0 .. 6 kept |
| --- | --- | --- | --- | --- |
| raw/03_code_python (spec 08: 5.26, AL 5.94) | 5.38 | 5.08 | 6.00 | .93 .88 .82 .76 .73 .71 .67 |
| chat/03_code_python | 6.45 | 6.13 | 7.38 | .99 .98 .98 .93 .92 .89 .85 |
| chat/01_prose_story | 0.64 | 0.66 | 1.66 | .46 .25 .16 .05 .05 .05 .07 |
| copy/03_code_python | 6.91 | 6.91 | 7.69 | 1.00 1.00 1.00 1.00 .99 .98 .97 |

"Against the target's own choice" stops a block's count where a kept draft differs from the recorded token (the
recorded prefix is then no longer the target's path), so it is a lower bound.
