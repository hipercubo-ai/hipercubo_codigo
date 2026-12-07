# hipercubo_codigo

> **Preview.** An early version of the idea: the code, the numbers and the API may still change.

Programming-language detection with a single
[Hipercubo](https://github.com/hipercubo-ai/hipercubo) neuron.

An 8D hypercube has 256 cells and 16 faces: one face per language. Each piece
of the code (character 2- to 4-grams, case kept, and tokens such as `fn`,
`:=`, `=>` or `#include`) learns where to deposit energy, and the cells learn
where to route it. The language is the face through which the most energy
leaves.

C · C++ · CSS · Go · HTML · Java · JavaScript · JSON · Markdown · Python ·
Ruby · Rust · Shell · SQL · TypeScript · YAML

## Accuracy

On files the neuron never saw, by length of the snippet (a random cut that
starts at a line):

| snippet | accuracy |
|---|---|
| 20 characters | 79.4% |
| 50 characters | 86.6% |
| 100 characters | 91.3% |
| 300 characters | 96.3% |
| 1,000 characters | 97.0% |
| whole file | **98.6%** |

The hardest pair is JavaScript and TypeScript: a snippet of TypeScript with no
type annotation is JavaScript. CSS, Shell and SQL have the fewest files in the
data (150 to 250 each), so their numbers are the least settled.

## A one-file library

```html
<script src="lib/hipercubo_codigo.js"></script>
<script>
  HipercuboCodigo.detect('fn main() { println!("hi"); }')
  // → { language: "rust", name: "Rust", confidence: 0.87, all: [...] }
</script>
```

It also works with `require` in Node. The file carries the whole model: the
table of pieces at 3 bits per number and the trip through the hypercube
already compiled into a 256 cells × 16 languages matrix. It depends on no
library and no runtime. `lib/hipercubo_codigo.js` is 1.03 MB, 580 KB gzipped,
and a snippet takes about 0.25 ms. On 1,200 test snippets it gives the same
answer as the PyTorch model every time.

`lib/example.html` is a page to paste code into.

## Data

Open-source files that were already on the machine: the Python standard
library and site-packages, Homebrew, Go modules, the Cargo registry,
`node_modules` and application bundles. Duplicates (same content) and minified
files are dropped, each language is capped at 1,500 files, and files are split
80 / 10 / 10 into train, validation and test, so no file is in two splits.
Training sees the same number of snippets per language, from 20 to 600
characters long.

## Run

The trained model, `model.pt` (7.7 MB, the one in `lib/hipercubo_codigo.js`),
is in the repository, so `predict` works right after cloning:

```bash
pip install torch numpy
python3 programming.py predict 'SELECT * FROM users;'
```

To train it again, make a list of source files (one path per line), then:

```bash
find /path/to/code -type f -size +1k -size -200k > files.txt
python3 programming.py data files.txt          # → data/train.jsonl, valid.jsonl, test.jsonl
python3 programming.py train                   # ~8 min on CPU → model.pt
python3 programming.py evaluate                # accuracy by snippet length and by language
python3 programming.py predict 'SELECT * FROM users;'
python3 programming.py export                  # builds lib/hipercubo_codigo.js
```

To also train on your own codebases, add them with `--repos`. They are split
by repository (a repository and its copies never land in two splits), capped
at 300 files per language per repository, and any file that looks like it
holds a credential is left out:

```bash
python3 programming.py data files.txt --repos ~/code/*
```

`hipercubo.py` is the neuron, the same one as in the
[hipercubo](https://github.com/hipercubo-ai/hipercubo) repository.
