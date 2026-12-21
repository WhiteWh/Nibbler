"""T2 fixture for Qwen3.8-Flash-Next (tests/forward/fixtures/flash_next/vision_t2.safetensors): the same test as
vision_fixtures.py t2 (docs/design/vision.md T2, injection identity), with Flash-Next's own embed_tokens rows (2560
wide). It needs no reference run: the engine must give the bits of the plain read when the rows of cells 40..259 come
in through a test-form media span. The two models share the tokenizer, so the ids are the Basalt golden's.

    python -I tools/ref/vision_t2_fn.py --model-dir <Qwen3.8-Flash-Next-NVFP4>
"""
import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NAME = "model.language_model.embed_tokens.weight"


def find(model_dir: Path, name: str):
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        if name in h:
            return f, 8 + n, h[name]
    raise SystemExit(f"{name} not in {model_dir}")


def write_safetensors(path: Path, tensors: dict, meta: dict) -> None:
    head, blobs, off = {"__metadata__": {k: str(v) for k, v in meta.items()}}, [], 0
    for k, a in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        dt = {np.dtype(np.int32): "I32", np.dtype(np.uint16): "BF16"}[a.dtype]
        head[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hj = json.dumps(head, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    a = ap.parse_args()
    g = json.loads((REPO / "tests/golden/basalt/copy/01_prose_english.json").read_text(encoding="utf-8"))
    ids = g["prompt"]["token_ids"][:300]
    s, n = 40, 220
    f, base, t = find(a.model_dir, NAME)
    if t["dtype"] != "BF16" or len(t["shape"]) != 2:
        raise SystemExit(f"{NAME}: {t['dtype']} {t['shape']}, expected BF16 [vocab][hidden]")
    width = t["shape"][1]
    E = np.memmap(f, np.uint16, "r", base + t["data_offsets"][0], tuple(t["shape"]))
    rows = np.ascontiguousarray(E[np.asarray(ids[s:s + n], np.int64)])
    meta = {"what": "design T2 (injection identity) for Qwen3.8-Flash-Next: a text read plainly and through a test-form media span",
            "token_ids": "[300] the first 300 prompt ids of tests/golden/basalt/copy/01_prose_english",
            "spans": f"[1][3] ({s}, 0, {n}): gh = 0 is the engine's test form, {n} rows at text positions",
            "rows": f"[{n}][{width}] BF16 bits: embed_tokens rows of token_ids[{s}:{s + n}], exactly as in the checkpoint",
            "created": time.strftime("%Y-%m-%d")}
    path = REPO / "tests/forward/fixtures/flash_next/vision_t2.safetensors"
    write_safetensors(path, {"token_ids": np.asarray(ids, np.int32), "spans": np.asarray([[s, 0, n]], np.int32),
                             "rows": rows}, meta)
    print(f"{path.relative_to(REPO)}: {path.stat().st_size / 1e6:.2f} MB, 300 ids, rows of cells {s}..{s + n - 1}, width {width}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
