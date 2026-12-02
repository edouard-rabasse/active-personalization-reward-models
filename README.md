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

`z = A e` and `r_u = w_uᵀ z`, fitted on the train users. `K` and the penalty are chosen on the dev users (`configs/shared_model.toml`). The fitted model is in `results/shared_model/`, so you don't need to refit it:

```python
from activepref.choices import held_out_users
from activepref.experiment import run_experiment
from activepref.shared_model import load_shared_model

model = load_shared_model()  # A (K, 1024), W (911, K) train weights, no annotator IDs stored
users = [u.project(model.A, model.b) for u in held_out_users("test")]
results, per_user = run_experiment(users, model.prior(), model.W)
```

`uv run fit-shared-model` refits it (about 15 min on a GPU) and rewrites `results/shared_model/`, including `selection.csv` with the dev scores of every `(K, lam)` and of the baselines. `load_shared_model` refuses a model fitted on other embeddings, another split or another config; refit after changing the fitting code.

### Second variant: slot intercepts

Annotators favor some slots (the position of a response among the four), and an embedding does not depend on where its response was shown. The `slots` variant adds one intercept per slot, `r_u = b_slot + w_uᵀ z`. `b` is fitted on the train users, shared by everyone and frozen for new users. Its baselines get the same intercepts, so each comparison measures what a model adds on top of position.

This is a second analysis, added after the pre-analysis plan. It has its own config (`configs/shared_model_slots.toml`) and its own folders, and never replaces the model above:

```python
model = load_shared_model(variant="slots")  # results/shared_model_slots/, with model.b (4,)
```

`uv run fit-shared-model --variant slots` refits it.

## Selection experiment

```bash
uv run run-selection --group dev                    # the model of the plan -> results/selection/dev/
uv run run-selection --group dev --variant slots    # with slot intercepts  -> results/selection_slots/dev/
```

Each run replays the five strategies on the eligible users of the group, on clean pool answers and with 10% and 20% of them flipped (R1). It writes the mean curves, the H1 and H1b tests (Holm-adjusted within each metric), the descriptive contrasts, the D-optimal against mutual-information agreement and a figure. Top-1 accuracy is the primary metric; the log-likelihood is a secondary metric added before the test run. Per-user tables contain annotator IDs and go to `data/`, which git ignores.

Use `--group dev` while developing; `--group test` is meant to be run once per variant.

## Other languages (R2)

`ACTIVEPREF_LANG=<lang>` runs any command on that language's split instead of the English one, with everything else unchanged. Every output folder gets the suffix `_<lang>`, so the languages never mix:

```bash
ACTIVEPREF_LANG=fr uv run fit-shared-model --variant slots          # -> results/shared_model_slots_fr/
ACTIVEPREF_LANG=fr uv run run-selection --group dev --variant slots # -> results/selection_slots_fr/dev/
```

## Fine-tuned encoder (LoRA)

A second encoder in place of e5: Qwen2.5-0.5B-Instruct with LoRA adapters (Hu et al., 2022), trained for one epoch on the train users' choices with the shared model's loss, then frozen. Each candidate is read out at the last token of its chat-template text (896 dimensions), cut at 512 tokens like e5. `configs/lora.toml` holds every training choice. Frozen Qwen without the adapter is the control: it separates what the training adds from what the backbone brings.

Training and encoding need a GPU (for English, about 2 h of training and 40 min of encoding on a 24 GB GPU). Adapters and Qwen caches go to `data/lora/`, or to `$ACTIVEPREF_LORA_DIR`. The fitted models and the selection results are in `results/`, so you don't need to rerun anything to read them.

```bash
uv run train-lora                                  # train users only -> data/lora/<tag>/
uv run encode-lora --encoder lora                  # Qwen + adapter; --encoder qwen for the frozen control
uv run fit-shared-model --variant lora             # also lora_slots, qwen, qwen_slots; K and lam chosen on dev
uv run run-selection --group dev --variant lora    # -> results/selection_lora/dev/
uv run compare-encoders --group dev                # e5, frozen Qwen and LoRA side by side -> results/encoders/dev/
```

As with e5, `--group test` is run once per variant. Under `ACTIVEPREF_LANG`, each language gets its own adapter, trained on its own train users with the English settings. `scripts/lora_pipeline.sh <lang> <variants...>` chains these stages on dev on a Slurm cluster and resumes where it stopped. [docs/lora_handoff.md](docs/lora_handoff.md) records the design, the runs and the deviations from the plan.

The report's LoRA tables are built from the files in `results/`:

```bash
uv run python scripts/lora_tables.py   # -> report/tables/tab_lora.tex and tab_lora_r2.tex
```

The script also prints the Holm correction across every encoder-by-language run.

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
