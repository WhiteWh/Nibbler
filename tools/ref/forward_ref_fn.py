"""Model-generic version of forward_ref.py: the same exact numpy reference, every size read from config.json.

Written for Qwen3.8-Flash-Next (hidden 2560, 48 layers, 512 experts top-10, 24 query heads, 48 GDN value heads) and
checked bit for bit against forward_ref.Model on Qwen4-35B-A3B. The arithmetic is forward_ref.py's (module doc there):
float32 values, every operation of a spec step in float64 from float32 inputs, one rounding; exact BF16 / NVFP4 / FP8
weights; the same order of every float64 sum, so on Qwen4 the logits equal forward_ref's bitwise. The number helpers
(r32, sigmoid, silu, bf16_to_f64, E4M3, decode_qs, rope_index, ...) are imported from forward_ref.py.

Checkpoints (duck interface of forward_ref.Checkpoint: dir, t, raw(name), w(name)):
  LocalCheckpoint(dir)          tensor table from the safetensors headers of a local folder (no tsv), memory maps
  HFCheckpoint(repo, revision)  tensor table from the remote safetensors headers (HTTP Range), tensors fetched on
                                first use with HTTP Range and kept one file per tensor under
                                $NIBBLER_REF_CACHE (~/.cache/nibbler-ref)/<repo>/<commit>/ (cap 25 GB, routed experts evicted
                                first); the token embedding and the 128 n-gram shards are read row by row.

    python -I tools/ref/forward_ref_fn.py compare --model-dir DIR 760,6511,314,9338,369
        forward_ref.Model and this Model on the same ids (local checkpoint): logits bitwise equal, top-10 equal
    python -I tools/ref/forward_ref_fn.py run [--model-dir DIR | --hf REPO[@REV]] (IDS | --text "...") [--text ...]
        top-10 next tokens after each prompt (several --text: one forward over all of them)
    python -I tools/ref/forward_ref_fn.py dump OUT IDS --model-dir DIR
        streams after the embedding and every layer, experts and logits of the last id (tests/forward/layer_dump)
Without --model-dir or --hf: --hf nvidia/Qwen3.8-Flash-Next-NVFP4. --text needs the Qwen tokenizer (tokenizer_ref.py
with the local Qwen4 tiktoken.model, identical to Flash-Next's tokenizer.json: same 248,044 tokens, merges, split
pattern and specials); without the `regex` module only ASCII text is accepted.
Run every process that touches weights under a memory limit, e.g.
    systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 python -I tools/ref/forward_ref_fn.py ...
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import struct
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fr = sys.modules.get("forward_ref") or _load("forward_ref")
r32, sigmoid, silu, round_bf16, bf16_to_f64 = fr.r32, fr.sigmoid, fr.silu, fr.round_bf16, fr.bf16_to_f64
E4M3, decode_qs, rope_index, rope_closed, span_rows = fr.E4M3, fr.decode_qs, fr.rope_index, fr.rope_closed, fr.span_rows
log_softmax, DTYPES = fr.log_softmax, fr.DTYPES
f32, f64 = np.float32, np.float64
P = fr.P                                           # "model.language_model."; tensor names are the same in both models

DEFAULT_REPO = "nvidia/Qwen3.8-Flash-Next-NVFP4"
CACHE = Path(os.environ.get("NIBBLER_REF_CACHE", Path.home() / ".cache" / "nibbler-ref"))   # per-tensor cache
QWEN4_DIR = Path(os.environ.get("NIBBLER_REF_TOKENIZER_DIR", "qwen4-nvfp4"))   # tiktoken.model + tokenizer_config.json for --text
UA = "python-urllib"
ROWS = (P + "embed_tokens.weight", P + "layers.1.ple.ple_embedding.ngram_embedding.shard_")   # read row by row


# --------------------------------------------------------------------------------------------- checkpoints

def _header(read) -> tuple[dict, int]:
    """(header without __metadata__, offset of the data) of a safetensors file; read(start, n) gives n bytes."""
    n = struct.unpack("<Q", read(0, 8))[0]
    if n > 1 << 28:
        raise ValueError(f"safetensors header of {n} bytes")
    hdr = json.loads(read(8, n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def _table(headers: dict[str, tuple[dict, int]]) -> dict[str, tuple]:
    t = {}
    for file, (hdr, base) in sorted(headers.items()):
        for name, h in hdr.items():
            b, e = h["data_offsets"]
            if name in t:
                raise ValueError(f"{name} in two files")
            t[name] = (h["dtype"], tuple(h["shape"]), e - b, file, base + b)
    return t


class LocalCheckpoint:
    """Tensors by name from the safetensors headers of every *.safetensors file in a folder; read-only memory maps."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        headers = {}
        for f in sorted(self.dir.glob("*.safetensors")):
            with open(f, "rb") as fh:
                headers[f.name] = _header(lambda s, n: (fh.seek(s), fh.read(n))[1])
        self.t = _table(headers)
        self.maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> np.ndarray:
        dt, shp, nbytes, file, off = self.t[name]
        if file not in self.maps:
            self.maps[file] = np.memmap(self.dir / file, dtype=np.uint8, mode="r")
        return self.maps[file][off:off + nbytes].view(DTYPES[dt]).reshape(shp)

    def w(self, name: str) -> np.ndarray:
        dt = self.t[name][0]
        a = self.raw(name)
        return bf16_to_f64(a) if dt == "BF16" else np.asarray(a, f64)


class _Rows:
    """Lazy 2-D tensor: [i] or [int array] fetches (and caches) only those rows."""

    def __init__(self, ck: "HFCheckpoint", name: str):
        self.ck, self.name = ck, name
        dt, self.shape, _, _, _ = ck.t[name]
        self.dtype = np.dtype(DTYPES[dt])
        self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self.ck.rows(self.name, [int(key)])[0]
        idx = np.asarray(key)
        if idx.dtype.kind not in "iu":
            raise TypeError("rows: an int or an int array")
        out = self.ck.rows(self.name, [int(i) for i in idx.ravel()])
        return out.reshape(idx.shape + (self.shape[1],))


class HFCheckpoint:
    """Tensors of a Hugging Face repo, fetched on first use with HTTP Range and cached one file per tensor.

    The commit is pinned at construction (HF API sha); the table comes from the remote safetensors headers (8-byte
    length, JSON header). prefetch(names) fetches many tensors at once, merging neighbours of one file into one
    request; big ranges are split over `conns` parallel connections. Routed experts are evicted (oldest use first)
    when the cache passes max_bytes."""

    def __init__(self, repo: str = DEFAULT_REPO, revision: str = "main", cache_dir=CACHE, conns: int = 8,
                 max_bytes: float = 25e9, log=None):
        self.repo = repo
        self.log = log or (lambda s: print(s, flush=True))
        self.conns = conns
        self.max_bytes = max_bytes
        self.downloaded = 0
        self.requests = 0
        self.lock = threading.Lock()
        self.inflight: dict[str, threading.Event] = {}
        self.urls: dict[str, str] = {}
        api = json.loads(self._fetch_url(f"https://huggingface.co/api/models/{repo}/revision/{revision}"))
        self.sha = api["sha"]
        self.dir = Path(cache_dir) / repo.replace("/", "--") / self.sha
        (self.dir / "tensors").mkdir(parents=True, exist_ok=True)
        (self.dir / "rows").mkdir(exist_ok=True)
        (self.dir / "headers").mkdir(exist_ok=True)
        cfgp = self.dir / "config.json"
        if not cfgp.exists():
            self._atomic(cfgp, self._fetch_url(self._resolve_url("config.json")))
        files = sorted(s["rfilename"] for s in api["siblings"] if s["rfilename"].endswith(".safetensors"))
        headers = {}
        for f in files:
            hp = self.dir / "headers" / (f + ".json")
            if not hp.exists():
                hdr, base = _header(lambda s, n, f=f: self._range(f, s, s + n))
                self._atomic(hp, json.dumps({"base": base, "header": hdr}).encode())
            d = json.loads(hp.read_text(encoding="utf-8"))
            headers[f] = (d["header"], d["base"])
        self.t = _table(headers)
        self.pool = ThreadPoolExecutor(conns)

    # ---- HTTP
    def _resolve_url(self, file: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.sha}/{file}"

    def _fetch_url(self, url: str, rng: tuple[int, int] | None = None) -> tuple[bytes, str] | bytes:
        hdrs = {"User-Agent": UA}
        if rng:
            hdrs["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
        last = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=120) as r:
                    data = r.read()
                    final = r.geturl()
                if rng and (len(data) != rng[1] - rng[0]):
                    raise IOError(f"short read {len(data)} of {rng[1] - rng[0]}")
                with self.lock:
                    self.requests += 1
                    self.downloaded += len(data)
                return (data, final) if rng else data
            except (urllib.error.URLError, OSError, IOError) as e:
                last = e
                if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404) and rng and url in self.urls.values():
                    raise                                  # expired signed URL: the caller re-resolves
                time.sleep(min(30, 1.5 * 2 ** attempt))
        raise IOError(f"{url}: {last}")

    def _range(self, file: str, start: int, end: int) -> bytes:
        for attempt in range(3):
            url = self.urls.get(file) or self._resolve_url(file)
            try:
                data, final = self._fetch_url(url, (start, end))
                if file not in self.urls and final != url:
                    self.urls[file] = final                 # the signed CDN URL: skips the redirect next time
                return data
            except urllib.error.HTTPError:
                self.urls.pop(file, None)
        raise IOError(f"{file}: range {start}-{end} failed")

    def _range_par(self, file: str, start: int, end: int, chunk: int = 32 << 20) -> bytes:
        if end - start <= chunk:
            return self._range(file, start, end)
        parts = [(s, min(end, s + chunk)) for s in range(start, end, chunk)]
        buf = bytearray(end - start)
        for (s, e), data in zip(parts, self.pool.map(lambda p: self._range(file, *p), parts)):
            buf[s - start:e - start] = data
        return bytes(buf)

    # ---- cache
    @staticmethod
    def _atomic(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_ident()}")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def _path(self, name: str) -> Path:
        return self.dir / "tensors" / name

    def cache_bytes(self) -> int:
        return sum(p.stat().st_size for p in (self.dir / "tensors").iterdir()) + \
            sum(p.stat().st_size for d in (self.dir / "rows").iterdir() for p in d.iterdir())

    def _evict(self) -> None:
        total = self.cache_bytes()
        if total <= self.max_bytes:
            return
        exp = sorted((p for p in (self.dir / "tensors").iterdir() if ".experts." in p.name),
                     key=lambda p: p.stat().st_mtime)
        for p in exp:
            if total <= 0.9 * self.max_bytes:
                break
            total -= p.stat().st_size
            p.unlink()
        self.log(f"  cache over {self.max_bytes / 1e9:.0f} GB: routed experts evicted, now {total / 1e9:.1f} GB")

    def prefetch(self, names) -> None:
        """Fetch every named tensor not yet cached; neighbours in one file (gap < 1 MiB) in one request."""
        mine, wait = [], []
        with self.lock:
            for n in dict.fromkeys(names):
                if n.startswith(ROWS) or self._path(n).exists():
                    continue
                if n in self.inflight:
                    wait.append(self.inflight[n])
                else:
                    self.inflight[n] = threading.Event()
                    mine.append(n)
        try:
            groups = []
            for n in sorted(mine, key=lambda n: (self.t[n][3], self.t[n][4])):
                _, _, nb, file, off = self.t[n]
                g = groups[-1] if groups else None
                if g and g[0] == file and off - g[2] < (1 << 20) and off + nb - g[1] <= (256 << 20):
                    g[2] = max(g[2], off + nb)
                    g[3].append(n)
                else:
                    groups.append([file, off, off + nb, [n]])

            def get(g):
                file, s, e, ns = g
                data = self._range_par(file, s, e)
                for n in ns:
                    _, _, nb, _, off = self.t[n]
                    self._atomic(self._path(n), data[off - s:off - s + nb])
            big = [g for g in groups if g[2] - g[1] > (32 << 20)]
            small = [g for g in groups if g[2] - g[1] <= (32 << 20)]
            for g in big:                                   # split over the pool themselves
                get(g)
            list(self.pool.map(get, small))
        finally:
            with self.lock:
                for n in mine:
                    self.inflight.pop(n).set()
        for ev in wait:
            ev.wait()
        if mine:
            self._evict()

    def rows(self, name: str, idx: list[int]) -> np.ndarray:
        dt, shp, nb, file, off = self.t[name]
        rb = nb // shp[0]
        d = self.dir / "rows" / name
        d.mkdir(exist_ok=True)
        need = sorted({i for i in idx if not (d / str(i)).exists()})

        def get(i):
            self._atomic(d / str(i), self._range(file, off + i * rb, off + (i + 1) * rb))
        list(self.pool.map(get, need))
        dtype = DTYPES[dt]
        return np.stack([np.frombuffer((d / str(i)).read_bytes(), dtype) for i in idx]) if idx else \
            np.zeros((0, shp[1]), dtype)

    def raw(self, name: str):
        dt, shp, nb, file, off = self.t[name]
        if name.startswith(ROWS):
            return _Rows(self, name)
        p = self._path(name)
        if not p.exists():
            self.prefetch([name])
        os.utime(p)
        if nb >= (1 << 20):
            return np.memmap(p, dtype=DTYPES[dt], mode="r", shape=shp)
        return np.frombuffer(p.read_bytes(), DTYPES[dt]).reshape(shp)

    def w(self, name: str) -> np.ndarray:
        dt = self.t[name][0]
        a = self.raw(name)
        return bf16_to_f64(a) if dt == "BF16" else np.asarray(a, f64)


# --------------------------------------------------------------------------------------------- model

class Model:
    """forward_ref.Model with every size from config.json (text_config) and the tensor shapes."""

    prod = fr.Model.prod                     # y = (W @ x.T).T in float64 (A1 emulation optional)
    hc_write = staticmethod(fr.Model.hc_write)
    rmsn = staticmethod(fr.Model.rmsn)
    expert = fr.Model.expert                 # NVFP4 expert: shapes come from the tensors

    def __init__(self, ck, emulate_a1: bool = False, log=None):
        self.ck = ck
        self.emu = emulate_a1
        self.kv_bf16 = False
        self.log = log or (lambda s: print(s, flush=True))
        self.pool = ThreadPoolExecutor(8)
        self.bg = ThreadPoolExecutor(1)                     # prefetch of the next layer (HFCheckpoint only)
        self.pending = None
        cfg = json.loads((Path(ck.dir) / "config.json").read_text(encoding="utf-8"))["text_config"]
        self.cfg = cfg
        g = cfg.get
        self.H = g("hidden_size")
        self.hc = g("hc_count")
        self.HW = self.hc * self.H                                          # stream width
        self.nl = g("num_hidden_layers")
        self.V = g("vocab_size")
        self.eps = g("rms_norm_eps")
        self.eos = g("eos_token_id")
        self.hd = g("head_dim")
        self.nq = g("num_attention_heads")
        self.nkv = g("num_key_value_heads")
        self.in_heads, self.in_kv, self.in_dim = g("indexer_n_heads"), g("indexer_kv_heads"), g("indexer_head_dim")
        self.budget, self.ratio = g("indexer_budget"), g("indexer_compress_ratio")
        self.lk, self.lv = g("linear_num_key_heads"), g("linear_num_value_heads")
        self.dk, self.dv = g("linear_key_head_dim"), g("linear_value_head_dim")
        self.ck_gdn = g("linear_conv_kernel_dim")
        self.ne, self.topk = g("num_experts"), g("num_experts_per_tok")
        self.ple_dim = g("ple_embed_dim")
        self.ngram = g("ngram_size")
        self.hpn = g("heads_per_ngram")
        self.ple_k = g("ple_conv_kernel_size")
        rp = cfg["rope_parameters"]
        self.theta = float(rp["rope_theta"])
        self.rot_dim = int(self.hd * rp["partial_rotary_factor"])
        self.half = self.rot_dim // 2
        sec = rp.get("mrope_section") or [self.half, 0, 0]
        i = np.arange(self.half)
        self.axis = np.where((i % 3 == 1) & (i < 3 * sec[1]), 1, np.where((i % 3 == 2) & (i < 3 * sec[2]), 2, 0))
        # what this reference implements; anything else is refused rather than computed wrongly
        need = [(self.eps, 1e-6, "rms_norm_eps"), (rp.get("rope_type"), "default", "rope_type"),
                (rp.get("mrope_interleaved", True), True, "mrope_interleaved"),
                (g("norm_topk_prob", True), True, "norm_topk_prob"), (g("hidden_act", "silu"), "silu", "hidden_act"),
                (g("output_gate_type", "sigmoid"), "sigmoid", "output_gate_type"),
                (g("attention_bias", False), False, "attention_bias"), (self.ngram, 3, "ngram_size"),
                (self.in_kv, 1, "indexer_kv_heads"), (self.ck_gdn, 4, "linear_conv_kernel_dim"),
                (g("tie_word_embeddings", False), False, "tie_word_embeddings"),
                (len(g("ple_layer_ids")), 1, "len(ple_layer_ids)")]
        for got, want, what in need:
            if got != want:
                raise ValueError(f"config.json text_config {what} = {got!r}, this reference implements {want!r}")
        nc = g("number_of_conv_states")
        if nc is not None and nc != self.ngram:
            raise ValueError(f"number_of_conv_states {nc} != ngram_size {self.ngram}")
        self.full = [t == "full_attention" for t in cfg["layer_types"]]
        if len(self.full) != self.nl or any(t not in ("full_attention", "linear_attention") for t in cfg["layer_types"]):
            raise ValueError("layer_types")
        self.ple_layer = g("ple_layer_ids")[0] - 1                  # counted from 1 (spec 06 2)
        if self.full[self.ple_layer]:
            raise ValueError("the PLE layer must be a linear-attention layer")
        self.mlp_dim = g("moe_intermediate_size")
        self.sh_dim = g("shared_expert_intermediate_size")
        self.lowrank = g("hc_lowrank")
        pe = f"{P}layers.{self.ple_layer}.ple."
        self.pe = pe
        self.ngh = (self.ngram - 1) * self.hpn                             # n-gram heads
        self.shard = pe + "ple_embedding.ngram_embedding.shard_"
        self.ng_rows, self.ng_w = ck.t[self.shard + "0.weight"][1]
        self.n_shards = sum(1 for k in ck.t if k.startswith(self.shard) and k.endswith(".weight"))
        if self.ng_w * self.ngh != self.ple_dim or self.n_shards != g("split_ngram_parts", self.n_shards):
            raise ValueError("n-gram table shape does not fit ple_embed_dim / heads / split_ngram_parts")
        self._check_shapes()
        self.mult = np.asarray(ck.raw(pe + "ple_embedding.layer_multipliers"), np.int64).copy()
        self.hsize = np.asarray(ck.raw(pe + "ple_embedding.ngram_heads_vocab_sizes"), np.int64).copy()
        self.hoff = np.asarray(ck.raw(pe + "ple_embedding.ngram_heads_offsets"), np.int64).copy()
        if len(self.mult) != self.ngram or len(self.hsize) != self.ngh or len(self.hoff) != self.ngh:
            raise ValueError("n-gram hash tensors")
        if int(self.hoff[-1] + self.hsize[-1]) > self.ng_rows * self.n_shards:
            raise ValueError("n-gram head offsets beyond the table")
        self.ng_scale = float(ck.w(pe + "ple_embedding.ngram_embedding.weight_scale")[0])   # BF16 or F32: exact

    def _check_shapes(self) -> None:
        H, HW, R = self.H, self.HW, self.lowrank
        nk, nv = self.lk * self.dk, self.lv * self.dv
        want = {P + "embed_tokens.weight": (self.V, H), "lm_head.weight": (self.V, H),
                P + "hyper_connection_mixer.input_mix_weight_down.weight": (R, HW),
                P + "hyper_connection_mixer.input_mix_weight_up.weight": (HW, R)}
        for L in range(self.nl):
            p = f"{P}layers.{L}."
            want[p + "attn_hyper_connection.block_inject_weight.weight"] = (self.hc, HW)
            want[p + "mlp.gate.weight"] = (self.ne, H)
            want[p + "mlp.shared_expert.gate_proj.weight"] = (self.sh_dim, H)
            want[p + "mlp.experts.0.gate_proj.weight"] = (self.mlp_dim, H // 2)
            want[p + "mlp.experts.0.down_proj.weight"] = (H, self.mlp_dim // 2)
            if self.full[L]:
                a = p + "self_attn."
                want[a + "q_proj.weight"] = (self.nq * 2 * self.hd, H)
                want[a + "k_proj.weight"] = (self.nkv * self.hd, H)
                want[a + "o_proj.weight"] = (H, self.nq * self.hd)
                want[a + "indexer.index_qk_proj.weight"] = ((self.in_heads + self.in_kv) * self.in_dim, H)
            else:
                a = p + "linear_attn."
                want[a + "in_proj_qkv.weight"] = (2 * nk + nv, H)
                want[a + "in_proj_z.weight"] = (nv, H)
                want[a + "in_proj_a.weight"] = (self.lv, H)
                want[a + "out_proj.weight"] = (H, nv)
        want[self.pe + "key_proj.weight"] = (HW, self.ple_dim)
        want[self.pe + "value_proj.weight"] = (H, self.ple_dim)
        for k, s in want.items():
            if tuple(self.ck.t[k][1]) != s:
                raise ValueError(f"{k}: shape {self.ck.t[k][1]}, config gives {s}")
        if self.ple_dim != self.H:
            raise ValueError("ple_embed_dim != hidden_size: the PLE value is added to the streams (spec 06 4.3)")

    # ---- prefetch (HFCheckpoint only; never changes a value)
    def layer_names(self, L: int) -> list[str]:
        p = f"{P}layers.{L}."
        out = [k for k in self.ck.t if k.startswith(p) and ".experts." not in k and "ngram_embedding.shard_" not in k]
        return out

    def prefetch_layer(self, L: int) -> None:
        pf = getattr(self.ck, "prefetch", None)
        if pf is None:
            return
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        pf(self.layer_names(L))
        if L + 1 < self.nl:
            self.pending = self.bg.submit(pf, self.layer_names(L + 1))

    # ---- hyper-connections (spec 01 4.4, 4.5)
    def hc_read(self, R: np.ndarray, mod: str, inject: bool = True, tr: dict | None = None):
        n, hc, H = R.shape[0], self.hc, self.H
        gain = 1.0 + self.ck.w(mod + ".hc_norm.weight").reshape(hc, H)
        R64 = R.astype(f64)
        ms = np.mean(R64 * R64, axis=2)
        rs = 1.0 / np.sqrt(ms + self.eps)
        xn = r32(R64 * rs[:, :, None] * gain)                                     # R1, R2
        xf = xn.reshape(n, hc * H)
        z = r32(self.prod(self.ck.w(mod + ".input_mix_weight_down.weight"), xf) / hc)  # R3
        lo = r32(silu(z))                                                          # R4
        a = r32(self.prod(self.ck.w(mod + ".input_mix_weight_up.weight"), lo))     # R5
        g = r32(sigmoid(a))
        mixed = r32((g.astype(f64) * xf.astype(f64)).reshape(n, hc, H).sum(axis=1) / hc)   # R6
        w = u = None
        if inject:
            u = r32(self.prod(self.ck.w(mod + ".block_inject_weight.weight"), xf) / hc)       # R7
            w = r32(2.0 * sigmoid(u))
        if tr is not None:
            tr.update(ms=ms, rs=rs, xn=xn, z=z, lo=lo, g=g, mixed=mixed, u=u, w=w)
        return mixed, w

    # ---- Gated DeltaNet (spec 02 4.1, decode form 5.2)
    def gdn(self, x: np.ndarray, seqs: list[tuple[int, int]], L: int, tr: dict | None = None) -> np.ndarray:
        p = f"{P}layers.{L}.linear_attn."
        n = x.shape[0]
        nk, nv, lk, lv, dk, dv, K = self.lk * self.dk, self.lv * self.dv, self.lk, self.lv, self.dk, self.dv, self.ck_gdn
        C = 2 * nk + nv
        m = r32(self.prod(self.ck.w(p + "in_proj_qkv.weight"), x))                   # step 1
        zr = r32(self.prod(self.ck.w(p + "in_proj_z.weight"), x))
        b = r32(self.prod(self.ck.w(p + "in_proj_b.weight"), x))
        a = r32(self.prod(self.ck.w(p + "in_proj_a.weight"), x))
        cw = self.ck.w(p + "conv1d.weight").reshape(C, K)
        u = np.empty((n, C), f32)
        for st, T in seqs:                                                          # step 2, causal, zero history
            mm = np.concatenate([np.zeros((K - 1, C), f64), m[st:st + T].astype(f64)])
            acc = cw[:, 0] * mm[0:T]
            for k in range(1, K):
                acc = acc + cw[:, k] * mm[k:T + k]
            u[st:st + T] = r32(acc)
        y = r32(silu(u))                                                            # step 3
        qr = y[:, :nk].reshape(n, lk, dk).astype(f64)                               # step 4
        kr = y[:, nk:2 * nk].reshape(n, lk, dk).astype(f64)
        v = y[:, 2 * nk:].reshape(n, lv, dv).astype(f64)
        qs = r32(qr / np.sqrt((qr * qr).sum(-1, keepdims=True) + self.eps) * dk ** -0.5)   # steps 6, 7
        kn = r32(kr / np.sqrt((kr * kr).sum(-1, keepdims=True) + self.eps))
        beta = r32(sigmoid(b))                                                      # step 5
        A = np.exp(self.ck.w(p + "A_log"))
        wsp = a.astype(f64) + self.ck.w(p + "dt_bias")
        softplus = np.where(wsp > 20, wsp, np.log1p(np.exp(np.minimum(wsp, 20))))
        g = -A * softplus
        dec = r32(np.exp(g))
        rep = lv // lk                                                              # value head h uses key head h // rep
        o = np.empty((n, lv, dv), f32)
        S = None
        for st, T in seqs:                                                          # step 8, token by token
            S = np.zeros((lv, dk, dv), f32)
            for i in range(st, st + T):
                knh = np.repeat(kn[i], rep, axis=0).astype(f64)
                qsh = np.repeat(qs[i], rep, axis=0).astype(f64)
                Sd = S.astype(f64) * dec[i].astype(f64)[:, None, None]
                pr = np.einsum("hij,hi->hj", Sd, knh)
                d = (v[i] - pr) * beta[i].astype(f64)[:, None]
                S = r32(Sd + knh[:, :, None] * d[:, None, :])
                o[i] = r32(np.einsum("hij,hi->hj", S.astype(f64), qsh))             # read from the NEW state
        o64 = o.astype(f64)                                                          # step 9
        nw = self.ck.w(p + "norm.weight")
        rr = r32(o64 / np.sqrt(np.mean(o64 * o64, -1, keepdims=True) + self.eps) * nw
                 * sigmoid(zr.reshape(n, lv, dv)))
        out = r32(self.prod(self.ck.w(p + "out_proj.weight"), rr.reshape(n, nv)))    # step 10
        if tr is not None:
            tr.update(m=m, g=g, beta=beta, kn=kn, qs=qs, v=y[:, 2 * nk:].reshape(n, lv, dv), o=o, S=S, out=out)
        return out

    # ---- full attention with the QSA indexer (spec 03 4.1-4.11, decode form 5.2)
    def rope(self, pos: np.ndarray):
        h = self.half
        inv = self.theta ** (-np.arange(h, dtype=f64) / float(h))
        if np.ndim(pos) == 2:   # [n, 3] (t, h, w): frequency i takes axis self.axis[i] (spec 16 3.1)
            th = np.asarray(pos, f64)[:, self.axis] * inv[None, :]
        else:
            th = np.asarray(pos, f64)[:, None] * inv[None, :]
        return r32(np.cos(th)), r32(np.sin(th))

    def rot(self, v: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        h, r = self.half, self.rot_dim
        v64 = v.astype(f64)
        c64, s64 = c.astype(f64), s.astype(f64)
        out = v64.copy()
        out[..., :h] = v64[..., :h] * c64 - v64[..., h:r] * s64
        out[..., h:r] = v64[..., h:r] * c64 + v64[..., :h] * s64
        return r32(out)

    def attn_project(self, x: np.ndarray, pos: np.ndarray, L: int):
        p = f"{P}layers.{L}.self_attn."
        n, hd, ih, idim = x.shape[0], self.hd, self.in_heads, self.in_dim
        qg = r32(self.prod(self.ck.w(p + "q_proj.weight"), x)).reshape(n, self.nq, 2 * hd)   # 4.4
        kraw = r32(self.prod(self.ck.w(p + "k_proj.weight"), x)).reshape(n, self.nkv, hd)
        v = r32(self.prod(self.ck.w(p + "v_proj.weight"), x)).reshape(n, self.nkv, hd)
        ik = r32(self.prod(self.ck.w(p + "indexer.index_qk_proj.weight"), x))
        c, s = self.rope(pos)
        cq, sq = c[:, None, :], s[:, None, :]
        q = self.rot(self.rmsn(qg[:, :, :hd], self.ck.w(p + "q_norm.weight")), cq, sq)      # 4.5
        k = self.rot(self.rmsn(kraw, self.ck.w(p + "k_norm.weight")), cq, sq)
        iq = self.rot(self.rmsn(ik[:, :ih * idim].reshape(n, ih, idim),
                                self.ck.w(p + "indexer.q_layernorm.weight")), cq, sq)      # 4.6
        return dict(q=q, k=k, v=v, gate=qg[:, :, hd:], r=ik[:, ih * idim:], iq=iq, c=c, s=s)

    def group_keys(self, r: np.ndarray, c: np.ndarray, s: np.ndarray, L: int) -> np.ndarray:
        """kg[g] for every complete group of one sequence (4.7): mean of `ratio` raw keys, norm, rotary at ratio*g."""
        cr = self.ratio
        ng = r.shape[0] // cr
        m = r32(r[:cr * ng].astype(f64).reshape(ng, cr, self.in_dim).sum(1) / cr)
        kn = self.rmsn(m, self.ck.w(f"{P}layers.{L}.self_attn.indexer.k_layernorm.weight"))
        return self.rot(kn, c[0:cr * ng:cr], s[0:cr * ng:cr])

    @property
    def full_upto(self) -> int:
        return self.budget + self.ratio - 1                                  # 2051: every cell attended up to here

    def select(self, t: int, iq: np.ndarray, kg64: np.ndarray):
        """Cells token t attends to (4.9): all up to budget + ratio - 1, else the best budget/ratio groups + tail."""
        T = t + 1
        if T <= self.full_upto:
            return None
        cr = self.ratio
        cg = T // cr
        score = np.maximum(iq.astype(f64) @ kg64[:cg].T, 0.0).sum(0)
        top = np.sort(np.argsort(-score, kind="stable")[:self.budget // cr])
        return np.concatenate([(cr * top[:, None] + np.arange(cr)).ravel(), np.arange(cr * cg, T)])

    def attend(self, q: np.ndarray, K64: np.ndarray, V64: np.ndarray):
        """4.10 for one token: q [nq, hd]; K64, V64 [n, nkv, hd]; query head h reads key/value head h // (nq/nkv)."""
        g, hd = self.nq // self.nkv, self.hd
        qh = q.astype(f64).reshape(self.nkv, g, hd)
        a = hd ** -0.5 * np.einsum("jhd,njd->jhn", qh, K64)
        a = np.exp(a - a.max(-1, keepdims=True))
        wt = a / a.sum(-1, keepdims=True)
        o = np.einsum("jhn,njd->jhd", wt, V64).reshape(self.nq, hd)
        return r32(o), wt.reshape(self.nq, -1)

    def attn(self, x: np.ndarray, pos: np.ndarray, seqs: list[tuple[int, int]], L: int,
             tr: dict | None = None) -> np.ndarray:
        n = x.shape[0]
        pr = self.attn_project(x, pos, L)
        if self.kv_bf16:
            pr["k"], pr["v"] = round_bf16(pr["k"]), round_bf16(pr["v"])
        o = np.empty((n, self.nq, self.hd), f32)
        wts = {}
        big = self.full_upto
        for st, T in seqs:
            sl = slice(st, st + T)
            K64, V64 = pr["k"][sl].astype(f64), pr["v"][sl].astype(f64)
            kg64 = self.group_keys(pr["r"][sl], pr["c"][sl], pr["s"][sl], L).astype(f64) if T > big else None
            for t in range(T):
                cells = self.select(t, pr["iq"][st + t], kg64) if T > big else None
                if cells is None:
                    o[st + t], wt = self.attend(pr["q"][st + t], K64[:t + 1], V64[:t + 1])
                else:
                    o[st + t], wt = self.attend(pr["q"][st + t], K64[cells], V64[cells])
                if tr is not None:
                    wts[st + t] = wt
        u = r32(o.astype(f64) * sigmoid(pr["gate"])).reshape(n, self.nq * self.hd)    # 4.11
        y = r32(self.prod(self.ck.w(f"{P}layers.{L}.self_attn.o_proj.weight"), u))
        if tr is not None:
            tr.update(pr, o=o, wts=wts, y=y)
        return y

    # ---- mixture of experts (spec 04 4.1, FP32 form 4.6; weights spec 05 4.2)
    def moe(self, x: np.ndarray, L: int, tr: dict | None = None):
        p = f"{P}layers.{L}.mlp."
        n, k = x.shape[0], self.topk
        lg = r32(self.prod(self.ck.w(p + "gate.weight"), x))                         # step 1
        z = r32(self.prod(self.ck.w(p + "shared_expert_gate.weight"), x))[:, 0]
        idx = np.argsort(-lg.astype(f64), axis=1, kind="stable")[:, :k]              # step 3, ties: lower index
        ls = np.take_along_axis(lg, idx, 1).astype(f64)
        t = np.exp(ls - ls[:, :1])
        wr = r32(t / t.sum(1, keepdims=True))                                        # step 4 (4.6 form)
        pf = getattr(self.ck, "prefetch", None)
        if pf is not None:
            pf([f"{p}experts.{int(e)}.{m}.{s}" for e in np.unique(idx) for m in ("gate_proj", "up_proj", "down_proj")
                for s in ("weight", "weight_scale", "weight_scale_2")])
        Y = np.zeros((n, k, self.H), f32)

        def run(e):
            rows, ranks = np.nonzero(idx == e)
            return rows, ranks, self.expert(L, int(e), x[rows])
        for rows, ranks, Ye in self.pool.map(run, np.unique(idx)):
            Y[rows, ranks] = Ye
        gs = r32(self.prod(self.ck.w(p + "shared_expert.gate_proj.weight"), x))     # step 8
        us = r32(self.prod(self.ck.w(p + "shared_expert.up_proj.weight"), x))
        hs = r32(silu(gs) * us.astype(f64))
        s = r32(self.prod(self.ck.w(p + "shared_expert.down_proj.weight"), hs))
        a = r32(sigmoid(z))                                                          # step 9
        out = r32(np.einsum("nr,nrc->nc", wr.astype(f64), Y.astype(f64))
                  + a.astype(f64)[:, None] * s.astype(f64))                          # steps 6d, 7, 10
        if tr is not None:
            tr.update(l=lg, z=z, idx=idx, w=wr, Y=Y, s=s, a=a, out=out)
        return out, idx, wr

    # ---- PLE / n-gram embedding (spec 06 4.1-4.3)
    def ngram_rows(self, ids: np.ndarray) -> np.ndarray:
        """ngh table rows per token of ONE sequence (4.1): heads 0..hpn-1 pairs, hpn..2hpn-1 triples."""
        eos, hp = self.eos, self.hpn
        x0 = np.asarray(ids, np.int64)
        p1 = np.concatenate([[eos], x0[:-1]]).astype(np.int64)
        p2 = np.concatenate([[eos, eos], x0[:-2]]).astype(np.int64)[:len(x0)]
        c2 = np.where(p1 == eos, eos, p2)
        mixed2 = (x0 * self.mult[0]) ^ (p1 * self.mult[1])
        mixed3 = mixed2 ^ (c2 * self.mult[2])
        rows = np.empty((len(x0), self.ngh), np.int64)
        rows[:, :hp] = mixed2[:, None] % self.hsize[None, :hp] + self.hoff[None, :hp]
        rows[:, hp:] = mixed3[:, None] % self.hsize[None, hp:] + self.hoff[None, hp:]
        return rows

    def ngram_e(self, rows: np.ndarray) -> np.ndarray:
        """Joined vector e [n, ple_embed_dim] (4.2): E4M3 byte x scale, exact in float32."""
        out = np.empty((rows.shape[0], self.ngh, self.ng_w), f32)
        nr = self.ng_rows
        if hasattr(self.ck, "rows"):                       # one batch of row reads per shard
            by = {}
            for i, j in np.ndindex(rows.shape):
                by.setdefault(int(rows[i, j]) // nr, []).append((i, j, int(rows[i, j]) % nr))
            for sh, lst in by.items():
                got = self.ck.rows(f"{self.shard}{sh}.weight", [r for _, _, r in lst])
                for (i, j, _), b in zip(lst, got):
                    out[i, j] = r32(E4M3[b] * self.ng_scale)
        else:
            for i, j in np.ndindex(rows.shape):
                g = int(rows[i, j])
                out[i, j] = r32(E4M3[self.ck.raw(f"{self.shard}{g // nr}.weight")[g % nr]] * self.ng_scale)
        return out.reshape(rows.shape[0], self.ple_dim)

    def group_norm(self, X: np.ndarray, gain64: np.ndarray) -> np.ndarray:
        X64 = X.astype(f64).reshape(X.shape[0], self.hc, self.H)
        r = 1.0 / np.sqrt(np.mean(X64 * X64, -1, keepdims=True) + self.eps)
        return r32(X64 * r * gain64.reshape(self.hc, self.H))

    def ple(self, R: np.ndarray, ids: np.ndarray, seqs: list[tuple[int, int]], tr: dict | None = None):
        p = self.pe
        n, HW, d, K = R.shape[0], self.HW, self.ngram, self.ple_k        # dilation = ngram_size (spec 06 2)
        rows = np.concatenate([self.ngram_rows(ids[st:st + T]) for st, T in seqs])
        e = self.ngram_e(rows)                                                        # step 6
        Km = r32(self.prod(self.ck.w(p + "key_proj.weight"), e))                      # step 7
        Vv = r32(self.prod(self.ck.w(p + "value_proj.weight"), e))
        Kn = self.group_norm(Km, 1.0 + self.ck.w(p + "norm_key.weight"))              # step 8
        Qn = self.group_norm(R.reshape(n, HW), 1.0 + self.ck.w(p + "norm_query.weight"))
        z = r32((Kn.astype(f64) * Qn.astype(f64)).sum(-1) / math.sqrt(self.H))       # step 9: 1/sqrt(hidden_size)
        z64 = z.astype(f64)
        u = r32(np.sign(z64) * np.sqrt(np.maximum(np.abs(z64), 1e-6)))                # step 10
        sg = r32(sigmoid(u))                                                           # step 11
        G = r32(sg.astype(f64)[:, :, None] * Vv.astype(f64)[:, None, :]).reshape(n, HW)
        N = self.group_norm(G, 1.0 + self.ck.w(p + "norm_conv.weight")).reshape(n, HW)   # step 12
        cw = self.ck.w(p + "conv1d.weight").reshape(HW, K)
        A = np.empty((n, HW), f32)
        hist = d * (K - 1)
        for st, T in seqs:                                                            # step 13, dilation d
            Nh = np.concatenate([np.zeros((hist, HW), f64), N[st:st + T].astype(f64)])
            acc = cw[:, K - 1] * Nh[hist:hist + T]
            for k in range(K - 2, -1, -1):
                acc = acc + cw[:, k] * Nh[d * k:d * k + T]
            A[st:st + T] = r32(acc)
        C = r32(silu(A))                                                               # step 14
        D = r32(G.astype(f64) + C.astype(f64))
        Rn = r32(R.reshape(n, HW).astype(f64) + D.astype(f64)).reshape(n, self.hc, self.H)   # step 15
        if tr is not None:
            tr.update(rows=rows, e=e, z=z, sg=sg, D=D)
        return Rn

    # ---- head (spec 07 4.1)
    def head(self, h: np.ndarray, chunk: int = 16384) -> np.ndarray:
        W = self.ck.raw("lm_head.weight")
        hx = np.asarray(h, f32)
        if self.emu:
            hx = round_bf16(hx)
        hx = hx.astype(f64)
        out = np.empty((h.shape[0], self.V), f32)
        for v0 in range(0, self.V, chunk):
            out[:, v0:v0 + chunk] = r32(bf16_to_f64(W[v0:v0 + chunk]) @ hx.T).T
        return out

    def embed(self, ids: np.ndarray) -> np.ndarray:
        e = r32(bf16_to_f64(self.ck.raw(P + "embed_tokens.weight")[np.asarray(ids, np.int64)]))
        return np.repeat(e[:, None, :], self.hc, axis=1)                               # hc copies (01 4.2 step 4)

    # ---- whole model, layer by layer over all rows of all sequences (forward_ref.Model.forward)
    def forward(self, seqs_ids: list[list[int]], dump: list[list[int]] | None = None,
                logits_at: list[list[int]] | None = None, media: list[list] | None = None,
                routes: bool = False) -> dict:
        seqs, st = [], 0
        for ids in seqs_ids:
            seqs.append((st, len(ids)))
            st += len(ids)
        n = st
        ids = np.concatenate([np.asarray(s, np.int64) for s in seqs_ids])
        pos = np.concatenate([np.arange(T) for _, T in seqs])
        over_rows, over_vals = [], []
        self.kv_bf16 = bool(self.emu and media is not None and any(media))
        if media is not None and any(media):
            if len(media) != len(seqs):
                raise ValueError("media: one entry per sequence")
            p3 = []
            for (s0, T), spans, sid in zip(seqs, media, seqs_ids):
                spans = spans or []
                p, d = rope_index(sid, spans)
                pc, dc = rope_closed(T, spans)
                if not np.array_equal(p, pc) or d != dc:
                    raise AssertionError("rope_index and the closed form disagree")
                p3.append(p)
                for cell, gh, gw, rows in spans:
                    k = span_rows(gh, gw)
                    rows = np.asarray(rows)
                    if rows.dtype != np.uint16 or rows.shape != (k, self.H) or cell < 0 or cell + k > T:
                        raise ValueError(f"media span at {cell}: rows must be uint16 BF16 [{k}][{self.H}]")
                    over_rows.append(s0 + cell + np.arange(k))
                    over_vals.append(r32(bf16_to_f64(rows)))
            pos = np.concatenate(p3)
        drows = [seqs[s][0] + q for s, ps in enumerate(dump or []) for q in ps]
        lrows = [seqs[s][0] + q for s, ps in enumerate(logits_at or []) for q in ps]
        t0 = time.perf_counter()
        R = self.embed(ids)
        if over_rows:
            R[np.concatenate(over_rows)] = np.concatenate(over_vals)[:, None, :]
        HW = self.HW
        streams = [R[drows].reshape(len(drows), HW).copy()]
        experts, eweights, inject = [], [], []
        all_idx, all_w = [], []
        for L in range(self.nl):
            self.prefetch_layer(L)
            if L == self.ple_layer:
                R = self.ple(R, ids, seqs)
            x, wa = self.hc_read(R, f"{P}layers.{L}.attn_hyper_connection")
            y = self.attn(x, pos, seqs, L) if self.full[L] else self.gdn(x, seqs, L)
            R = self.hc_write(R, y, wa)
            x, wm = self.hc_read(R, f"{P}layers.{L}.mlp_hyper_connection")
            y, idx, wr = self.moe(x, L)
            R = self.hc_write(R, y, wm)
            streams.append(R[drows].reshape(len(drows), HW).copy())
            experts.append(idx[drows])
            eweights.append(wr[drows])
            inject.append(np.stack([wa[drows], wm[drows]], axis=1))
            if routes:
                all_idx.append(idx)
                all_w.append(wr)
            self.log(f"  layer {L:2d} {'attn' if self.full[L] else 'gdn '} done, {time.perf_counter() - t0:7.1f} s")
        h, _ = self.hc_read(R[lrows], P + "hyper_connection_mixer", inject=False)
        logits = self.head(h) if lrows else np.zeros((0, self.V), f32)
        self.log(f"  head done, {time.perf_counter() - t0:7.1f} s for {n} rows")
        out = dict(streams=np.stack(streams, axis=1) if drows else None,
                   experts=np.stack(experts, axis=1).astype(np.int32) if drows else None,
                   expert_weights=np.stack(eweights, axis=1) if drows else None,
                   inject=np.stack(inject, axis=1) if drows else None,
                   h=h, logits=logits, seconds=time.perf_counter() - t0, rows=n)
        if routes:
            out.update(routes=np.stack(all_idx, axis=1).astype(np.int32), route_weights=np.stack(all_w, axis=1))
        return out


# --------------------------------------------------------------------------------------------- tokenizer

def _ascii_regex() -> types.ModuleType:
    """Stand-in for the `regex` module, enough for tokenizer_ref on ASCII text: \\p{L} -> A-Za-z, \\p{N} -> 0-9."""
    mod = types.ModuleType("regex")

    def compile_(pat, flags=0):
        pat = pat.replace(r"|\p{N}|", r"|[0-9]|")
        pat = pat.replace(r"\p{L}", "A-Za-z").replace(r"\p{M}", "").replace(r"\p{N}", "0-9")
        return re.compile(pat, flags | re.ASCII)
    mod.compile, mod.escape = compile_, re.escape
    return mod


def tokenizer(model_dir: Path = QWEN4_DIR):
    try:
        import regex  # noqa: F401
        ascii_only = False
    except ImportError:
        sys.modules["regex"] = _ascii_regex()
        ascii_only = True
    tok = (sys.modules.get("tokenizer_ref") or _load("tokenizer_ref")).Tokenizer(model_dir)
    tok.ascii_only = ascii_only
    return tok


def encode(tok, text: str) -> list[int]:
    if getattr(tok, "ascii_only", False) and not text.isascii():
        raise ValueError("without the regex module only ASCII text can be encoded")
    return tok.encode(text)


# --------------------------------------------------------------------------------------------- commands

def top10(tok, lp: np.ndarray) -> list[str]:
    return [f"{int(t):7d} {lp[t]:9.4f} {tok.decode([int(t)])!r}" for t in np.argsort(-lp, kind="stable")[:10]]


def mem_rss() -> str:
    try:
        for line in open("/proc/self/status", encoding="ascii"):
            if line.startswith("VmHWM"):
                return line.split(":")[1].strip()
    except OSError:
        pass
    return "?"


def cmd_compare(model_dir: Path, ids: list[int]) -> int:
    ck = LocalCheckpoint(model_dir)
    tok = tokenizer(model_dir)
    print(f"ids {ids} = {tok.decode(ids)!r}")
    t0 = time.perf_counter()
    a = fr.Model(ck, log=lambda s: None).forward([ids], logits_at=[list(range(len(ids)))])
    t1 = time.perf_counter()
    b = Model(ck, log=lambda s: None).forward([ids], logits_at=[list(range(len(ids)))])
    t2 = time.perf_counter()
    la, lb = a["logits"], b["logits"]
    eq = np.array_equal(la, lb)
    eqb = np.array_equal(la.view(np.uint32), lb.view(np.uint32))
    eqh = np.array_equal(a["h"].view(np.uint32), b["h"].view(np.uint32))
    top_a = np.argsort(-la, axis=1, kind="stable")[:, :10]
    top_b = np.argsort(-lb, axis=1, kind="stable")[:, :10]
    print(f"forward_ref.Model {t1 - t0:.1f} s, forward_ref_fn.Model {t2 - t1:.1f} s; {len(ids)} positions")
    print(f"logits equal (np.array_equal) {eq}; bit patterns equal {eqb}; final h bitwise equal {eqh}; "
          f"top-10 equal at every position {bool(np.array_equal(top_a, top_b))}; max |diff| "
          f"{float(np.abs(la.astype(f64) - lb.astype(f64)).max()):.3g}")
    lp = log_softmax(lb[-1:])[0]
    print("top-10 after the last id (generic Model):")
    print("\n".join(top10(tok, lp)))
    greedy = [int(np.argmax(lb[i])) for i in range(len(ids))]
    print(f"greedy next token per position: {[tok.decode([g]) for g in greedy]}")
    print(f"peak RSS {mem_rss()}")
    return 0 if (eq and eqb) else 1


def cmd_run(ck, prompts: list[list[int]], labels: list[str]) -> int:
    tok = tokenizer()
    m = Model(ck)
    c = m.cfg
    print(f"model: hidden {m.H}, {m.nl} layers ({sum(m.full)} attention), {m.ne} experts top-{m.topk}, "
          f"q heads {m.nq}/kv {m.nkv}, GDN value heads {m.lv}/key {m.lk}, n-gram {m.n_shards} x [{m.ng_rows}, "
          f"{m.ng_w}], scale {m.ng_scale!r} ({ck.t[m.pe + 'ple_embedding.ngram_embedding.weight_scale'][0]}), "
          f"max_position_embeddings {c.get('max_position_embeddings')}")
    res = m.forward(prompts, logits_at=[[len(p) - 1] for p in prompts])
    lp = log_softmax(res["logits"])
    for i, (p, lab) in enumerate(zip(prompts, labels)):
        print(f"\n{lab!r} ids {p}")
        print("\n".join(top10(tok, lp[i])))
    print(f"\n{res['seconds']:.1f} s for {res['rows']} rows; peak RSS {mem_rss()}")
    if isinstance(ck, HFCheckpoint):
        print(f"downloaded {ck.downloaded / 1e9:.2f} GB in {ck.requests} requests; cache {ck.cache_bytes() / 1e9:.2f} GB "
              f"at {ck.dir}")
    return 0


def cmd_dump(ck, ids: list[int], out: str) -> int:
    """Streams of the last position after the embedding and after every layer, its experts and logits, in the
    files tests/forward/layer_dump writes (f32 [layers + 1][4 hidden], i32 [layers][top-k], f32 [vocab])."""
    m = Model(ck)
    last = len(ids) - 1
    ys, moe = [], m.moe
    def moe_tap(x, L):   # the MLP block's output of the last row
        y, idx, wr = moe(x, L)
        ys.append(np.asarray(y[last], np.float32))
        return y, idx, wr
    m.moe = moe_tap
    res = m.forward([ids], dump=[[last]], logits_at=[[last]])
    np.stack(ys).tofile(out + ".mlpy")
    res["streams"][0].astype(np.float32).tofile(out + ".streams")
    res["experts"][0].astype(np.int32).tofile(out + ".experts")
    res["expert_weights"][0].astype(np.float32).tofile(out + ".weights")
    res["inject"][0].astype(np.float32).tofile(out + ".inject")
    res["logits"][0].astype(np.float32).tofile(out + ".logits")
    print(f"dump: {len(ids)} ids, next token {int(np.argmax(res['logits'][0]))}, {res['seconds']:.1f} s")
    return 0


def main(argv: list[str]) -> int:
    def opt(flag):
        nonlocal argv
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
            return v
        return None
    model_dir = opt("--model-dir")
    hf = opt("--hf")
    texts = []
    while (t := opt("--text")) is not None:
        texts.append(t)
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "compare":
        return cmd_compare(Path(model_dir or QWEN4_DIR), [int(s) for s in argv[1].split(",")])
    if cmd == "dump":   # dump <out prefix> <id,id,...> --model-dir D
        return cmd_dump(LocalCheckpoint(model_dir), [int(v) for v in argv[2].split(",")], argv[1])
    if cmd == "run":
        if model_dir:
            ck = LocalCheckpoint(model_dir)
        else:
            repo, _, rev = (hf or DEFAULT_REPO).partition("@")
            ck = HFCheckpoint(repo, rev or "main")
        tok = tokenizer()
        prompts = [encode(tok, t) for t in texts] or [[int(s) for s in argv[1].split(",")]]
        labels = texts or [tok.decode(prompts[0])]
        return cmd_run(ck, prompts, labels)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
