# Qwen3.8-Flash-Next

Nibbler also runs **Qwen3.8-Flash-Next**, the larger model of the same family as Qwen4-35B-A3B, from NVIDIA's NVFP4
checkpoint ([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)) with the
DFlash 2 drafter made for it ([incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)).
It needs the 128 GB machine. Measured on a DGX Spark-design machine (GB10, 128 GB, Linux).

A server is built for one model's sizes (`src/model/geometry.h`): the Flash-Next server is its own binary, and
[nibbler-hub](hub.md) puts both behind one address.

## The two models

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- |
| hidden | 2048 | 2560 |
| layers (GDN + attention) | 40 (30 + 10) | 48 (36 + 12) |
| experts x top-k x inner | 256 x 8 x 512 | 512 x 10 x 640 |
| shared expert inner | 512 | 640 |
| attention q / kv heads | 16 / 2 | 24 / 2 |
| GDN key / value heads | 16 / 32 | 16 / 48 |
| hyper-connection rank | 256 | 320 |
| n-gram table | 10M rows, in memory | 20M rows in 128 shards (51 GB), mapped from the file |
| native context | 1M | 256K (512K and more with YaRN, below) |
| weights on the GPU | ~23 GB | ~82 GB |

## Build and run

```bash
NIBBLER_CMAKE_ARGS=-DNIBBLER_MODEL_FLASH_NEXT=ON bash build.sh fn all     # binaries in build/fn/bin
build/fn/bin/nibbler --model-dir <Qwen3.8-Flash-Next-NVFP4> --drafter-dir <Qwen3.8-Flash-Next-DFlash2> \
    --w4-file <flash-next-w4>/dense-nvfp4.safetensors --slots 3 --ctx 524288 --kv-gib 21 --snapshots 8 --image-cache-mib 128
```

- The n-gram table (51 GB) is not copied into memory: the engine maps its file read-only and the GPU reads its rows
  through the page cache (`ple::kSharded`). Keep the checkpoint on a fast SSD.
- **Pictures.** Flash-Next's vision tower is Qwen4's (same 27 blocks, 1152 wide), with the merger writing 2560-wide
  rows instead of 2048: the same kernels, the width from `geom::G::hidden`. It reads text in screenshots, several
  pictures in one request, in all three chat APIs, and a picture inside a 35K-token prompt (35 s to read). It takes
  1.6 GB (tower 1.1, picture cache 0.5). At 3 x 512K with `--kv-gib 22` three 500K prompts arriving at once took the
  free memory down to 3 GiB; `--kv-gib 21 --image-cache-mib 128` (1,522,688 tokens, still 3 x 504K) keeps it at
  7.3 GiB or more: the long-document test found 3/3 on both turns, each second turn read 32-46 new tokens in 0.2 s.
  Fewer than 8 snapshots lose the second turns' cache (each re-read 504K in about 4 minutes).
  `vision_tests t2` (the image rows through chunk borders give the bits of the plain read) passes with Flash-Next's
  own fixture (`tools/ref/vision_t2_fn.py`); `--no-vision` leaves the tower out. Video works as with Qwen4 when
  `ffmpeg` and `ffprobe` are on the PATH: a 4.5 s clip of two scenes (1,471 prompt tokens) is described in order
  and its text read, in 2 s.
- The drafter's taps are the mean of the four hyper-connection streams after layers 5, 15, 25, 35 and 45, as its
  model card says.

## What differs from Qwen4

- **Chat format.** Flash-Next has its own `chat_template.jinja`: reasoning effort sentences for low and xhigh (medium
  and high have none; the default is xhigh, as in the template), thinking off as `<think>\n\n</think>\n\n`, its own
  tools block, tool results grouped into one user turn in `<tool_response>` tags. The encoder writes it
  (`Encoder::Impl::render_flash_next`); `tests/golden/flash_next` holds the template's own renderings of the Basalt
  goldens' chat requests and of the format's cases (`tests/chat/gen_flash_next.py`, jinja2 + tokenizers), and the
  encoder gives the same text and the same ids on all 45. The parser treats `\n</think>\n\n` and the newlines before
  a call as separators.
- **Context past 256K.** The attention's rotary angles take YaRN's form (Hugging Face's `_compute_yarn_parameters`:
  beta 32 / 1, attention factor 0.1 ln f + 1) when `--ctx` is above the native 262,144 positions, with the factor
  ctx / 262,144, as llama.cpp-based servers set it. `NIBBLER_YARN=<factor>` overrides it, `0` turns it off. Below
  the native window the form is the exact one, bit for bit.
- **dense_w4 side file.** Flash-Next has its own, fitted with `tools/w4cal` on publishable text only (below). The
  shared expert stays BF16: its down projection has K = 640, and the K8 and NVFP4 forms of the shared expert in
  `src/kern/moe` are cut for Qwen4's shapes.
- **Stage-2 forms built for Qwen4's shapes stay off**: the 8-bit routed experts (moe_a8, k4x2), the K8 shared expert,
  dense_a8, and the prompt options prompt_r16 / prompt_hc2 (the generic hyper-connection read has no form for them).
  The serving set on Flash-Next is gdn, attn_q, attn_k, attn_o, hc (int8 and E4M3 kernels of its own, `src/kern/hc
  generic.cu`), head, moe_y, kv8 and dense_w4.

## Making the dense_w4 side file

```bash
python -I tools/w4cal/corpus.py --out <corpus>          # publishable text only: stdlib, pydoc, Nibbler's code and docs
build/fn/bin/w4_calib <corpus>/<half A> <hA>             # the Hessians, one run per half of the corpus
build/fn/bin/w4_calib <corpus>/<half B> <hB>
python -I tools/w4cal/w4cal.py --hess <hA> <hB> --types gdn_in,gdn_out,attn_q,attn_k,attn_v,attn_ik,attn_o \
    --out <flash-next-w4>/dense-nvfp4.safetensors
```

The file of 2026-12-21 (132 matrices: GDN in/out and the attention projections, fitted on 520K tokens) has sha256
`e48204b1ec4fc5cadb1a3c21ab7b01b3b699c045141fbded7cf32442aa4d13ac`, the one the engine checks for on this model
(`kW4Known`). The Hessians take about 17 GB on disk. Without the file, `dense_w4` rounds the same matrices to
nearest (RTN).

## Accuracy

The gate (`tests/gate`, `tools/gate/compare.py --cumulative`) against the model's own stage-1 run on the same
weights: mean KL divergence of the next-token distribution and the change of NLL on the output positions, B - A,
with its 95 % bound.

| Candidate | Mean KLD | dNLL (95 % bound) | Result |
| --- | --- | --- | --- |
| serving set without dense_w4 | 0.025 | -0.004 | PASS |
| serving set + dense_w4, calibrated side file | 0.062 | +0.0003 (+0.0061) | PASS |
| serving set + dense_w4 by RTN, Qwen4's skip list | 0.081 | | PASS |
| serving set + dense_w4 by RTN on every matrix | | | FAIL |

## Speed

One request, greedy, thinking off, 300 tokens, the drafter on, tokens a second (`nibbler-run`, the second of two
runs; the other server is a llama.cpp-based one with a Q5 GGUF of the same model, on the same machine):

| Prompt | Nibbler, serving set + dense_w4 | llama.cpp-based, Q5 GGUF |
| --- | --- | --- |
| a Python function | 130 | 43-56 |
| why the sky is blue | 82 | 45 |
| 17 x 23 | 103 | 45 |
| a short story | 57 | 34-39 |
| the causes of World War I | 72 | 41-43 |

dense_w4 on top of the serving set, A B B A, the same build:

| Prompt | without | with |
| --- | --- | --- |
| a Python function | 103.0 / 120.7 | 129.6 / 132.9 |
| why the sky is blue | 65.0 / 75.4 | 82.7 / 89.0 |
| a short story | 42.2 / 48.1 | 52.0 / 57.0 |

## Many agents, long contexts

The KV pool in kv8 takes 14,016 bytes a token (with the Key16 copy 14,808). With the weights at ~82 GB on the GPU
the room for contexts is about 22 GiB:

| Slots x context | --kv-gib | Pool | Free memory, least seen | Long-document test |
| --- | --- | --- | --- | --- |
| 3 x 512K | 22 | 1,595,136 tokens | 7 GiB | 3/3 found at 504K, both turns; turn 2 from the cache in 0.2 s |
| 2 x 512K | 16 | 1,159,936 tokens | 9 GiB | 2/2 found at 504K |
| 4 x 512K | 27.5, no Key16 | 2,106,624 tokens | 3 GiB as four 500K prompts arrive | 4/4 found on both turns once, but the second turns read their 504K again (no room to keep them); a second run was stopped by the memory guard: not safe on a 128 GB machine |

Writing speed with three 504K-token conversations in the cache, 3 x 512K, dense_w4 on (800 tokens each, tokens a
second):

| Agents writing at once | Per agent | All together |
| --- | --- | --- |
| 1 | 80 | 80 |
| 2 | 46-49 | 90 |
| 3 | 42-46 | 126 |

Prompt reading is about 2,000 tokens a second at 500K, one prompt at a time.
