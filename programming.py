"""
hipercubo_codigo: programming-language detection with a single Hipercubo neuron.

An 8D hypercube has 256 cells and 16 faces: one face per language. Each piece
of the code (a character 2- to 4-gram, or a token) goes through a hash (crc32)
and picks a row of the table, which says where it deposits energy.

Usage:
    python3 programming.py data files.txt [more.txt …]       # list of source files → data/*.jsonl
    python3 programming.py train                             # → model.pt
    python3 programming.py predict "fn main() { println!(\"hi\"); }"
    python3 programming.py export                            # → lib/hipercubo_codigo.js (int3)

Data: open-source files already installed on the machine (Python standard
library, Homebrew, Go modules, Cargo registry, node_modules, …), split by file.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hipercubo import Neuron

HERE = Path(__file__).parent
DATA = HERE / "data"
MODEL = HERE / "model.pt"
LANGUAGES = ["c", "cpp", "css", "go", "html", "java", "javascript", "json",
             "markdown", "python", "ruby", "rust", "shell", "sql", "typescript", "yaml"]
NAMES = {"c": "C", "cpp": "C++", "css": "CSS", "go": "Go", "html": "HTML", "java": "Java",
         "javascript": "JavaScript", "json": "JSON", "markdown": "Markdown", "python": "Python",
         "ruby": "Ruby", "rust": "Rust", "shell": "Shell", "sql": "SQL", "typescript": "TypeScript",
         "yaml": "YAML"}
EXTENSIONS = {"c": "c", "cpp": "cpp", "cc": "cpp", "cxx": "cpp", "hpp": "cpp", "hh": "cpp",
              "css": "css", "scss": "css", "go": "go", "html": "html", "htm": "html", "java": "java",
              "js": "javascript", "mjs": "javascript", "cjs": "javascript", "json": "json",
              "md": "markdown", "py": "python", "rb": "ruby", "rs": "rust", "sh": "shell",
              "bash": "shell", "zsh": "shell", "sql": "sql", "ts": "typescript", "tsx": "typescript",
              "yml": "yaml", "yaml": "yaml"}
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9_]+")
LENGTHS = [20, 50, 100, 300, 1000, 0]          # test snippet lengths in characters (0 = whole file)
MAX_FILE = 10_000                             # "whole file" means up to this many characters


def pieces(text, buckets):
    """Character 2- to 4-grams of the code (case kept) plus its tokens, as (bucket ids, counts)."""
    t = f" {text} "
    keys = [f"{n}:{t[i:i + n]}" for n in (2, 3, 4) for i in range(len(t) - n + 1)]
    keys += ["w:" + w for w in TOKEN.findall(text)]
    c = Counter(zlib.crc32(k.encode()) % buckets for k in keys) or Counter([0])
    return np.fromiter(c.keys(), np.int64), np.fromiter(c.values(), np.float32)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def language_of(path):
    name = path.rsplit("/", 1)[-1].lower()
    if ".min." in name or name.endswith(".d.ts") or name in ("package-lock.json",):
        return None
    return EXTENSIONS.get(name.rsplit(".", 1)[-1]) if "." in name else None


def minified(text):
    lines = text.split("\n")
    return max(map(len, lines)) > 1000 or len(text) / len(lines) > 150


def build(args):
    """Read the listed files, drop duplicates and minified ones, cap each language, split by file."""
    rng = random.Random(0)
    paths = {}
    for f in args.lists:
        for p in Path(f).read_text().split("\n"):
            lang = language_of(p)
            if lang:
                paths.setdefault(lang, []).append(p)
    DATA.mkdir(exist_ok=True)
    out = {s: open(DATA / f"{s}.jsonl", "w") for s in ("train", "valid", "test")}
    seen = set()
    for lang in LANGUAGES:
        ps = sorted(set(paths.get(lang, [])))
        rng.shuffle(ps)
        kept = 0
        for p in ps:
            if kept >= args.per_language:
                break
            try:
                text = Path(p).read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            text = text.replace("\r\n", "\n")[:MAX_FILE * 2]
            h = hashlib.md5(text.encode()).digest()
            if len(text.strip()) < 200 or minified(text) or h in seen:
                continue
            seen.add(h)
            kept += 1
            r = h[0] % 10                                   # split by file: 80 / 10 / 10
            split = "test" if r == 0 else "valid" if r == 1 else "train"
            out[split].write(json.dumps({"lang": lang, "path": p, "text": text}) + "\n")
        print(f"  {NAMES[lang]:<11} {kept:>5} files (of {len(ps)})")
    if args.repos:
        add_repos(args, out, seen)
    for f in out.values():
        f.close()


# files that look like they hold a credential are left out of training altogether
SECRET = re.compile(r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."
                    r"|(?i:(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"])"
                    r"|(?i:(postgres|mysql|mongodb(\+srv)?|redis)://[^\s'\"]+:[^\s'\"]+@)")

SKIP_DIRS = {"node_modules", ".git", "vendor", "dist", "build", ".build", ".next", "out", "target", "coverage",
             "__pycache__", ".venv", "venv", "bin", "obj", "Pods", ".turbo", ".cache", "public"}


def add_repos(args, out, seen):
    """Real codebases, split by repository (never by file): no repository is in two splits.
    At most per_repo files per language per repository, so one big project does not dominate."""
    counts = {s: Counter() for s in out}
    secrets = 0
    roots = sorted(r for r in args.repos if os.path.isdir(r) and not Path(r).name.startswith("."))
    names = {Path(r).name for r in roots}

    def group(name):
        """A copy or branch checkout such as "myapp-feature-42" goes with "myapp"."""
        base = [n for n in names if name.startswith(n + "-")]
        return min(base, key=len) if base else name

    for root in roots:
        name = Path(root).name
        r = hashlib.md5(group(name).encode()).digest()[0] % 10      # by repository: 70 / 10 / 20
        split = "test" if r < 2 else "valid" if r == 2 else "train"
        files = {}
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                p = os.path.join(dp, f)
                lang = language_of(p)
                if lang:
                    files.setdefault(lang, []).append(p)
        rng = random.Random(name)
        for lang, ps in sorted(files.items()):
            rng.shuffle(ps)
            kept = 0
            for p in ps:
                if kept >= args.per_repo:
                    break
                try:
                    if not 200 < os.path.getsize(p) < 400_000:
                        continue
                    text = Path(p).read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                text = text.replace("\r\n", "\n")[:MAX_FILE * 2]
                h = hashlib.md5(text.encode()).digest()
                if len(text.strip()) < 200 or minified(text) or h in seen:
                    continue
                if SECRET.search(text):
                    secrets += 1
                    continue
                seen.add(h)
                kept += 1
                out[split].write(json.dumps({"lang": lang, "path": p, "repo": name, "text": text}) + "\n")
            counts[split][lang] += kept
    print(f"  left out {secrets} files that look like they hold a credential")
    for split, c in counts.items():
        print(f"  repositories → {split}: {sum(c.values())} files · " + ", ".join(f"{NAMES[l]} {n}" for l, n in c.most_common()))


def read(split):
    with open(DATA / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def snippet(text, n, rng):
    """About n characters starting at a random line (n = 0: the whole file)."""
    if not n:
        return text[:MAX_FILE]
    lines = text.split("\n")
    for _ in range(10):
        i = rng.randrange(len(lines))
        s = "\n".join(lines[i:])[:n]
        if len(s.strip()) >= min(n, 20) * 0.6:
            return s
    return text[:n]


def train_set(rows, per_language, rng, buckets):
    """per_language snippets per language (spread over its files), of log-uniform length from 20 to 600
    characters. Languages with few files get more snippets per file, so every face sees the same amount."""
    files = Counter(r["lang"] for r in rows)
    X, y = [], []
    for r in rows:
        for _ in range(math.ceil(per_language / files[r["lang"]])):
            n = int(math.exp(rng.uniform(math.log(20), math.log(600))))
            X.append(pieces(snippet(r["text"], n, rng), buckets))
            y.append(LANGUAGES.index(r["lang"]))
    return X, torch.tensor(y)


def test_set(rows, n, buckets, seed=1):
    rng = random.Random(seed)
    return [pieces(snippet(r["text"], n, rng), buckets) for r in rows], torch.tensor([LANGUAGES.index(r["lang"]) for r in rows])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def forward(m, X):
    """X: list of (ids, counts). Same as Neuron.forward, with repeated pieces counted once."""
    ids = torch.from_numpy(np.concatenate([x[0] for x in X]))
    w = torch.from_numpy(np.concatenate([x[1] for x in X]))
    owner = torch.repeat_interleave(torch.arange(len(X)), torch.tensor([len(x[0]) for x in X]))
    blobs = m.blob(m.table(ids)) * w[:, None]
    e = blobs.new_zeros(len(X), blobs.shape[1]).index_add_(0, owner, blobs)
    frac = e @ m.hipercubo.matrix() / e.sum(-1, keepdim=True).clamp_min(1e-8)
    return frac[:, :m.classes] * m.scale


def classify(m, X, bs=512):
    with torch.no_grad():
        return torch.cat([forward(m, X[i:i + bs]).argmax(-1) for i in range(0, len(X), bs)])


def open_model():
    saved = torch.load(MODEL)
    a = saved["args"]
    m = Neuron(d=a["d"], classes=len(LANGUAGES), buckets=a["buckets"])
    m.load_state_dict(saved["state"])
    m.eval()
    return m, a


def report(m, rows, buckets):
    accs = {}
    for n in LENGTHS:
        X, y = test_set(rows, n, buckets)
        accs[n or "file"] = (classify(m, X) == y).float().mean().item()
    return accs


def train(args):
    rng = random.Random(0)
    t0 = time.time()
    tr, va, te = read("train"), read("valid"), read("test")
    Xtr, ytr = train_set(tr, args.per_language, rng, args.buckets)
    Xva, yva = test_set(va, 100, args.buckets)
    print(f"{len(LANGUAGES)} languages · {args.d}D hypercube ({2 ** args.d} cells, {2 * args.d} faces) · "
          f"{len(tr)} training files → {len(Xtr)} snippets ({time.time() - t0:.0f}s to hash)", flush=True)
    torch.manual_seed(0)
    m = Neuron(d=args.d, classes=len(LANGUAGES), buckets=args.buckets)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    g = torch.Generator().manual_seed(0)
    best, state = -1.0, None
    for ep in range(args.epochs):
        t0 = time.time()
        order = torch.randperm(len(Xtr), generator=g).tolist()
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            loss = F.cross_entropy(forward(m, [Xtr[k] for k in idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (classify(m, Xva) == yva).float().mean().item()
        print(f"  epoch {ep + 1}: validation (100 chars) {acc:.2%} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    torch.save({"args": {"d": args.d, "buckets": args.buckets}, "state": state}, MODEL)
    print("test, by snippet length:")
    for n, acc in report(m, te, args.buckets).items():
        print(f"  {str(n) + ' chars' if n != 'file' else 'whole file':<12} {acc:.2%}")


def evaluate(args):
    m, a = open_model()
    te = read("test")
    print(f"{len(te)} test files")
    for n, acc in report(m, te, a["buckets"]).items():
        print(f"  {str(n) + ' chars' if n != 'file' else 'whole file':<12} {acc:.2%}")
    X, y = test_set(te, 100, a["buckets"])
    p = classify(m, X)
    print("per language, 100 chars:")
    for k, lang in enumerate(LANGUAGES):
        sel = y == k
        wrong = Counter(LANGUAGES[i] for i in p[sel & (p != k)].tolist()).most_common(2)
        print(f"  {NAMES[lang]:<11} {(p[sel] == k).float().mean().item():6.1%}  ({sel.sum().item()} files)  "
              f"confused with: {', '.join(f'{NAMES[l]} {c}' for l, c in wrong)}")


def predict(args):
    m, a = open_model()
    with torch.no_grad():
        frac = forward(m, [pieces(args.text, a["buckets"])])[0] / m.scale
    print(f"  {NAMES[LANGUAGES[frac.argmax()]]}  (fraction of the energy that drains through each face)")
    for v, k in zip(*frac.topk(5)):
        print(f"  {NAMES[LANGUAGES[k]]:<11} {v:6.1%}  {'█' * round(30 * v.item())}")


# ---------------------------------------------------------------------------
# One-file JavaScript library
# ---------------------------------------------------------------------------
JS = """/*! hipercubo_codigo.js · programming-language detector made of one neuron (8D hypercube, 16 languages) */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.HipercuboCodigo = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var M = __MODEL__;
  var T = __TABLE__;
  var bytes = typeof atob === "function"
    ? Uint8Array.from(atob(T), function (c) { return c.charCodeAt(0); })
    : new Uint8Array(Buffer.from(T, "base64"));
  var D = M.d, CELLS = 1 << D, C = M.l.length, B = M.b, Q = (1 << (B - 1)) - 1, K = D + 2;
  var TOKEN = /[A-Za-z_][A-Za-z0-9_]*|[^\\sA-Za-z0-9_]+/g;

  var CRC = new Uint32Array(256);
  for (var n = 0; n < 256; n++) { var c = n; for (var k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c >>> 0; }
  // crc32 over the UTF-8 bytes of code points, without building strings
  function crcByte(c, b) { return CRC[(c ^ b) & 0xFF] ^ (c >>> 8); }
  function crcPoint(c, p) {
    if (p < 0x80) return crcByte(c, p);
    if (p < 0x800) return crcByte(crcByte(c, 0xC0 | (p >> 6)), 0x80 | (p & 63));
    if (p < 0x10000) return crcByte(crcByte(crcByte(c, 0xE0 | (p >> 12)), 0x80 | ((p >> 6) & 63)), 0x80 | (p & 63));
    return crcByte(crcByte(crcByte(crcByte(c, 0xF0 | (p >> 18)), 0x80 | ((p >> 12) & 63)), 0x80 | ((p >> 6) & 63)), 0x80 | (p & 63));
  }
  // bucket of the key prefix + points[i .. i + len)
  function bucket(prefix, points, i, len) {
    var c = 0xFFFFFFFF;
    c = crcByte(crcByte(c, prefix), 58);                   // "2:", "3:", "4:" or "w:"
    for (var k = i; k < i + len; k++) c = crcPoint(c, points[k]);
    return ((c ^ 0xFFFFFFFF) >>> 0) % M.n;
  }
  function points(s) { var out = []; for (var ch of s) out.push(ch.codePointAt(0)); return out; }

  // number j of bucket i, unpacked from B bits
  function param(i, j) {
    var p = (i * K + j) * B, v = 0;
    for (var t = 0; t < B; t++, p++) v |= ((bytes[p >> 3] >> (p & 7)) & 1) << t;
    return (v - Q) * M.e[j];
  }
  function softplus(x) { return Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0); }

  // the code becomes pieces (character 2- to 4-grams, case kept, plus tokens); count each bucket
  function count(code) {
    var t = points(" " + code + " "), counts = new Map(), id, m;
    for (var n = 2; n <= 4; n++) for (var i = 0; i + n <= t.length; i++) {
      id = bucket(48 + n, t, i, n); counts.set(id, (counts.get(id) || 0) + 1);
    }
    TOKEN.lastIndex = 0;
    while ((m = TOKEN.exec(code))) {
      var p = points(m[0]); id = bucket(119, p, 0, p.length); counts.set(id, (counts.get(id) || 0) + 1);
    }
    return counts;
  }

  // each bucket deposits a gaussian blob of energy on the cells. On the corners of a cube the
  // gaussian splits into one factor per axis, so the 256 cells are built by doubling, axis by axis
  var e = new Float64Array(CELLS), f = new Float64Array(CELLS), g0 = new Float64Array(D), g1 = new Float64Array(D);
  function detect(code) {
    e.fill(0);
    count(String(code).replace(/\\r\\n/g, "\\n")).forEach(function (times, id) {
      var width = 0.4 + softplus(param(id, D)) * 0.5, dose = softplus(param(id, D + 1)), k2 = 1 / (2 * width * width), s = 1;
      for (var a = 0; a < D; a++) {
        var c = Math.tanh(param(id, a)) * 0.5;
        g0[a] = Math.exp(-(c + 0.5) * (c + 0.5) * k2); g1[a] = Math.exp(-(c - 0.5) * (c - 0.5) * k2); s *= g0[a] + g1[a];
      }
      f[0] = 1;
      for (var a = 0, size = 1; a < D; a++, size *= 2)
        for (var i = size - 1; i >= 0; i--) { f[2 * i + 1] = f[i] * g1[a]; f[2 * i] = f[i] * g0[a]; }
      var w = times * dose / s;
      for (var c = 0; c < CELLS; c++) e[c] += f[c] * w;
    });
    // the matrix carries the energy to the faces
    var mass = 0;
    for (var c = 0; c < CELLS; c++) mass += e[c];
    var z = new Float64Array(C), mx = -Infinity, sum = 0;
    for (var c = 0; c < CELLS; c++) { var ec = e[c]; if (ec) for (var k = 0; k < C; k++) z[k] += ec * M.m[c * C + k]; }
    for (var k = 0; k < C; k++) { z[k] = z[k] / (mass || 1) * M.s; mx = Math.max(mx, z[k]); }
    var all = M.l.map(function (id, k) { var p = Math.exp(z[k] - mx); sum += p; return { language: id, name: M.names[k], p: p }; });
    all.forEach(function (r) { r.p /= sum; });
    all.sort(function (a, b) { return b.p - a.p; });
    return { language: all[0].language, name: all[0].name, confidence: all[0].p, all: all };
  }

  return { detect: detect, languages: M.l.slice() };
});
"""


def export(args):
    """Table at `bits` per number (one scale per column, bit-packed, base64) and the hypercube
    already compiled into a cells × languages matrix."""
    m, a = open_model()
    with torch.no_grad():
        W = m.table.weight.numpy()
        mat = m.hipercubo.matrix()[:, :len(LANGUAGES)].numpy()
    q = 2 ** (args.bits - 1) - 1
    scale = np.abs(W).max(0) / q
    ints = (np.clip(np.round(W / scale), -q, q) + q).astype(np.uint32).ravel()
    bits = ((ints[:, None] >> np.arange(args.bits)) & 1).astype(np.uint8).ravel()   # least significant bit first
    table = np.packbits(bits, bitorder="little").tobytes()
    model = {"d": a["d"], "b": args.bits, "n": W.shape[0], "s": round(m.scale.item(), 4),
             "e": [float(f"{v:.6g}") for v in scale], "m": [round(float(v), 5) for v in mat.ravel()],
             "l": LANGUAGES, "names": [NAMES[c] for c in LANGUAGES]}
    js = JS.replace("__MODEL__", json.dumps(model, ensure_ascii=False, separators=(",", ":")))
    js = js.replace("__TABLE__", json.dumps(base64.b64encode(table).decode()))
    out = HERE / "lib" / ("hipercubo_codigo.js" if args.bits == 3 else f"hipercubo_codigo-int{args.bits}.js")
    out.parent.mkdir(exist_ok=True)
    out.write_text(js, encoding="utf-8")
    print(f"{out.relative_to(HERE)}: {len(js.encode()) / 1e6:.2f} MB (table {len(table) / 1e6:.2f} MB in binary)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("lists", nargs="+")
    d.add_argument("--per-language", type=int, default=1500)
    d.add_argument("--repos", nargs="*", default=[], help="real codebases, split by repository")
    d.add_argument("--per-repo", type=int, default=300)
    t = sub.add_parser("train")
    t.add_argument("--d", type=int, default=8)
    t.add_argument("--buckets", type=int, default=200_000)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--per-language", type=int, default=8000)
    sub.add_parser("evaluate")
    e = sub.add_parser("export")
    e.add_argument("--bits", type=int, default=3)
    p = sub.add_parser("predict")
    p.add_argument("text")
    args = ap.parse_args()
    torch.set_num_threads(6)
    {"data": build, "train": train, "evaluate": evaluate, "predict": predict, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
