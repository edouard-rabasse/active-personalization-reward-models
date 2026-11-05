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

## Tests and lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Data license

Community Alignment is released under CC-BY-4.0. Cite Zhang et al., "Cultivating Pluralism in Algorithmic Monoculture: The Community Alignment Dataset", ICLR 2026.
