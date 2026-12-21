# Writes Nibbler's README scoreboard (stats.svg): one picture of flat tiles on the banner's dark band. On top what it
# runs (model, the two machines, memory), then the best numbers of the latest speed test, each keyed by its series
# colour as on the dashboard (writing blue, reading orange), and at the bottom NVIDIA's checkpoint (NVIDIA green).
# The numbers are the user's speed tests: writing 2026-12-17 (server 0.4.2, 37437a8, the speed options; BENCHMARKS.md), new code,
# and 8 at once 2026-12-17 (server 0.4.2), prefill 2026-12-19 (aad6926, what became 0.4.3, with prompt_hc2); the
# checkpoint's scores from README "The model files" (GPQA) and "Accuracy against the original BF16 model" (KL divergence to BF16 on code, 0.4.2 as
# served, against llama.cpp's GGUF of the same checkpoint). Change them here and run it again
# (python docs/readme/stats.py docs/readme/stats.svg).
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
INFO = [  # big text, small text after it, what, detail
    ("Qwen4", "NVFP4", "the 35B-A3B coding model", "in NVIDIA's 4-bit weight format"),
    ("RTX Spark", "", "N1X laptops, Windows on Arm", "the Surface Laptop Ultra"),
    ("DGX Spark", "", "GB10, Linux (DGX OS)", "the same chip, a systemd service"),
    ("64 / 128", "GB", "memory, shared by CPU and GPU", "128 GB tested, 64 GB runs"),
]
TILES = [  # big number, unit, what, detail, series
    ("1,249", "tok/s", "rewriting a C++ file", "3.5x Basalt, 15x llama.cpp", "write"),
    ("575", "tok/s", "editing a file like an agent", "1.8x Basalt, 7x llama.cpp", "write"),
    ("264", "tok/s", "writing new code, one request", "1.6x Basalt, 4.5x llama.cpp", "write"),
    ("572", "tok/s", "8 requests at once, in total", "1.2x Basalt, 4.3x llama.cpp", "write"),
    ("8,382", "tok/s", "prefill, reading a prompt", "5,582 tok/s at 1M tokens, 1.38x Basalt", "read"),
    ("411", "tok/s", "mean speed of 15 writing tests", "1.9x Basalt, 6.4x llama.cpp", "write"),
]
CHECKPOINT = ("THE CHECKPOINT NIBBLER RUNS", "nvidia/Qwen4-35B-A3B-NVFP4",
              "Quantized by NVIDIA with Model Optimizer from Qwen's official Qwen4-35B-A3B · Apache 2.0")
SCORES = [("86.7", "GPQA Diamond", "BF16 model: 86.5"), ("0.0275", "KLD to BF16, code", "llama.cpp: 0.0299")]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
NVIDIA, NEUTRAL = "#76b900", "#9c9c9c"
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, PAD, GAP = 1120, 24, 16
INFO_H, TILE_H, CP_H = 101, 126, 101
H = 2 * PAD + INFO_H + 2 * TILE_H + CP_H + 3 * GAP
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def card(s, x, y, w, h, accent):
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 12:.1f}" width="3" height="{h - 24:.1f}" fill="{accent}"/>')


label = ("Nibbler: " + "; ".join(" ".join(p for p in (a, b, c) if p) for a, b, c, _ in INFO) + ". Speeds: "
         + "; ".join(f"{n} {u} {w}" for n, u, w, _, _ in TILES) + f". {CHECKPOINT[1]}, NVIDIA's NVFP4 checkpoint, "
         "the one Nibbler runs: GPQA Diamond 86.7 (BF16 86.5), KL divergence to BF16 on code 0.0275 (llama.cpp 0.0299)")
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     f'aria-label="{escape(label)}">']
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>')
s.append(f'<g font-family="{SANS}">')

# What it runs: four cards across.
y = PAD
w = (W - 2 * PAD - 3 * GAP) / 4
for i, (big, small, what, detail) in enumerate(INFO):
    x = PAD + i * (w + GAP)
    card(s, x, y, w, INFO_H, NEUTRAL)
    tail = f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="7">{escape(small)}</tspan>' if small else ""
    s.append(f'<text x="{x + 20:.1f}" y="{y + 46:.1f}" font-size="30" font-weight="600" fill="{INK}">{escape(big)}{tail}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 71:.1f}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 89:.1f}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

# The speeds: three by two.
y0 = PAD + INFO_H + GAP
w = (W - 2 * PAD - 2 * GAP) / 3
for i, (num, unit, what, detail, series) in enumerate(TILES):
    c, r = i % 3, i // 3
    x, y = PAD + c * (w + GAP), y0 + r * (TILE_H + GAP)
    card(s, x, y, w, TILE_H, SERIES[series])
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
             f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')

# NVIDIA's checkpoint: one wide card and its two scores.
y = y0 + 2 * (TILE_H + GAP)
sw = 184
cw = W - 2 * PAD - 2 * (sw + GAP)
card(s, PAD, y, cw, CP_H, NVIDIA)
kicker, name, note = CHECKPOINT
s.append(f'<text x="{PAD + 22}" y="{y + 38}" font-size="13" font-weight="600" letter-spacing="1.5" fill="{NVIDIA}">{escape(kicker)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 68}" font-size="28" font-weight="600" fill="{INK}">{escape(name)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 90}" font-size="13" fill="{INK2}">{escape(note)}</text>')
for i, (num, what, detail) in enumerate(SCORES):
    x = PAD + cw + GAP + i * (sw + GAP)
    card(s, x, y, sw, CP_H, NVIDIA)
    s.append(f'<text x="{x + 20}" y="{y + 48}" font-size="34" font-weight="600" fill="{INK}">{escape(num)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 72}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 90}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

s.append('</g>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
