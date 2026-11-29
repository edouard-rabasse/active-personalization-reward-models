# Active personalization of reward models

CS329H project by Alexandre Roger, Edouard Rabasse and Ethan Cohen.

We test whether choosing which comparisons a new user answers (D-optimal design) gives a better personalized reward model than choosing them at random. We don't collect new data: we replay annotator choices from the [Community Alignment](https://huggingface.co/datasets/facebook/community-alignment-dataset) dataset.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root:

```bash
uv sync
```

This creates `.venv` with Python 3.12 and the pinned dependencies. Run scripts with `uv run ...` and add packages with `uv add <package>`.

## Dataset

```bash
uv run prepare-data
```

The first run downloads `community_alignment.csv` (1.9 GB) from Hugging Face into `data/raw/`, then converts it to Parquet files in `data/processed/`. The download is pinned to one revision of the dataset (v1.1), so we all work on the same data. You don't need a Hugging Face account. The `data/` folder is not tracked by git.

To keep the data somewhere else, for example on Google Drive when using Colab, set `ACTIVEPREF_DATA_DIR` to that folder.

To load it in Python:

```python
from activepref.data import load_annotators, load_comparisons

comps = load_comparisons()  # all languages
en = load_comparisons(lang="en")  # English only
annotators = load_annotators()
```

If you haven't run `prepare-data`, the first call to `load_comparisons` runs it for you.

`load_comparisons` returns one row per comparison: a prompt, four candidate responses (`response_a` to `response_d`), and `chosen`, the index of the one the annotator picked. [data/README.md](data/README.md) describes every column, how the files are built, the main numbers, and the quirks to know before modeling.

## Embeddings

Each candidate is embedded with frozen [`multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large) on `"query: " + prompt + " " + response` (current turn only). A copy is on [Hugging Face](https://huggingface.co/datasets/edouard-rabasse/community-alignment-e5-embeddings), so no GPU is needed:

```bash
uv run embed --download   # or `uv run embed` to recompute (~1 h on a GPU)
```

```python
from activepref.embeddings import load_embeddings

E = load_embeddings(en["comparison_id"])  # (n, 4, 1024) float32, NaN for missing candidates
```

If the format changes, bump `EMBEDDING_VERSION`, re-upload and update `HUB_REVISION` in `src/activepref/embeddings.py`.

## Shared model

`z = A e` and `r_u = b_slot + w_uᵀ z`, fitted on the train users. `b` holds one intercept per slot (the position of the response among the four), shared by every user and frozen for new users: it captures the annotators' position bias, which the embeddings cannot see. The baselines get the same intercepts, so every comparison between models measures what they add on top of position. `K` and the penalty are chosen on the dev users (`configs/shared_model.toml`). The fitted model is in `results/shared_model/`, so you don't need to refit it:

```python
from activepref.choices import held_out_users
from activepref.experiment import run_experiment
from activepref.shared_model import load_shared_model

model = load_shared_model()  # A (K, 1024), W (911, K) train weights (no annotator IDs), b (4,)
users = [u.project(model.A, model.b) for u in held_out_users("test")]
results, per_user = run_experiment(users, model.prior(), model.W)
```

`uv run fit-shared-model` refits it (about 15 min on a GPU) and rewrites `results/shared_model/`, including `selection.csv` with the dev scores of every `(K, lam)` and of the baselines. `load_shared_model` refuses a model fitted on other embeddings, another split or another config; refit after changing the fitting code.

## Tests and lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

CI runs the same checks on every pull request (`.github/workflows/ci.yml`).

## Data license

Community Alignment is released under CC-BY-4.0. Cite Zhang et al., "Cultivating Pluralism in Algorithmic Monoculture: The Community Alignment Dataset", ICLR 2026.

The embeddings are released under the same license and contain no text. The encoder is MIT-licensed (Wang et al., 2024).
