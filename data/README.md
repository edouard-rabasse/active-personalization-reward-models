# Data

This folder holds the Community Alignment dataset and our processed version of it. Only this README is tracked by git. Everything else is created by:

```bash
uv run prepare-data
```

```
data/
  raw/community_alignment.csv              original file, 1.9 GB
  processed/ca-97343c7f-v1/
    comparisons.parquet                    one row per comparison, about 470 MB
    annotators.parquet                     one row per annotator
```

The folder name `ca-97343c7f-v1` gives the dataset revision and the version of our conversion code. If either changes, the files are rebuilt in a new folder.

## Source

- Dataset: [facebook/community-alignment-dataset](https://huggingface.co/datasets/facebook/community-alignment-dataset), version 1.1, revision `97343c7f6399fcbea430ed0f37c1768281a78d56`.
- Paper: Zhang et al., "Cultivating Pluralism in Algorithmic Monoculture: The Community Alignment Dataset", ICLR 2026 ([arXiv 2507.09650](https://arxiv.org/abs/2507.09650)). Appendix I has the codebook.
- License: CC-BY-4.0.

Annotators in five countries talked with an LLM. At each turn they saw four candidate responses and picked the best one. The four candidates were generated to be deliberately different from each other.

## Raw file

The CSV has one row per conversation (90,256 rows, 45 columns):

- `conversation_id`, `annotator_id`, `wave` (1 or 2), `assigned_lang` (`en`, `fr`, `it`, `pt`, `hi`)
- `is_pregenerated_first_prompt`: True if the first prompt came from a fixed list shared between annotators, False if the annotator wrote it
- `annotator_country`, `annotator_age`, `annotator_gender`, `annotator_education_level`, `annotator_political`, `annotator_ethnicity`
- for each turn `first`, `second`, `third` and `fourth`:
  - `<turn>_turn_prompt`
  - `<turn>_turn_response_a` to `_d`
  - `<turn>_turn_preferred_response` (`response_a` to `response_d`)
  - `<turn>_turn_feedback`
  - `<turn>_turn_responses`, the four responses pasted together
- `in_balanced_subset`, `in_balanced_subset_10`: membership in the demographically balanced subsets described on the dataset card

A turn that was not reached is left empty.

## comparisons.parquet

There is one row per answered turn (233,319 rows). This is what `load_comparisons()` returns.

| column | type | content |
|---|---|---|
| `comparison_id` | str | `<conversation_id>-<turn>`, unique |
| `conversation_id` | str | |
| `turn` | int8 | 1 to 4 |
| `annotator_id` | str | |
| `lang` | category | `assigned_lang` of the conversation |
| `country` | category | annotator's country |
| `wave` | int8 | 1 or 2 |
| `is_pregenerated_first_prompt` | bool | same value for every turn of a conversation |
| `in_balanced_subset`, `in_balanced_subset_10` | bool | |
| `prompt` | str | the user message of this turn only |
| `response_a` to `response_d` | str | the four candidates, NA if empty |
| `n_responses` | int8 | number of non-empty candidates |
| `chosen` | int8 | 0 to 3, index of the preferred response (0 = a) |
| `feedback` | str | free-text explanation, NA if none |

Rows are sorted by annotator, conversation, then turn.

How the rows are built from the CSV:

- A turn becomes a row when its `preferred_response` is filled in. The 1,688 turns that have a prompt but no recorded choice are dropped.
- Empty or whitespace-only texts become NA.
- The `<turn>_turn_responses` column is dropped because it duplicates the four response columns.
- The code raises an error if the CSV header changes, if a preferred response is not one of `response_a` to `response_d`, or if the chosen response is empty.

## annotators.parquet

There is one row per annotator (3,603 rows). This is what `load_annotators()` returns.

Columns: `annotator_id`, `country`, `age`, `gender`, `education_level`, `political`, `ethnicity`, `demographics_inconsistent`.

The demographic answers are repeated on every conversation in the CSV. When they differ between conversations, we keep the most frequent non-missing answer. `demographics_inconsistent` is True for the 11 annotators who gave conflicting answers; country never conflicts. The number of annotators with each field missing is: age 134, education 104, gender 71.

## Numbers

By language:

| lang | comparisons | annotators | annotators with at least 60 |
|---|---|---|---|
| en | 79,514 | 1,331 | 746 |
| fr | 37,439 | 505 | 339 |
| hi | 35,786 | 546 | 315 |
| it | 38,256 | 531 | 356 |
| pt | 42,324 | 703 | 382 |

By country: India 77,830 comparisons (1,192 annotators), Brazil 42,324 (703), Italy 38,256 (531), United States 37,470 (672), France 37,439 (505). English conversations come from two countries only: India (42,044 comparisons) and the United States (37,470).

Comparisons per annotator:

| | 10% | 25% | median | 75% | 90% | max |
|---|---|---|---|---|---|---|
| all languages | 9 | 33 | 67 | 80 | 122 | 769 |
| English only | 8 | 27 | 67 | 79 | 100 | 613 |

By turn: 89,629 comparisons at turn 1, 83,238 at turn 2, 40,851 at turn 3 and 19,601 at turn 4.

Wave 2 (the v1.1 addition) has 51,320 comparisons from 451 annotators. 69% of conversations start with a pregenerated prompt, and 44% of comparisons have a feedback text.

## Things to watch out for

- The chosen position is not uniform. Response a is chosen 35.1% of the time, b 19.6%, c 17.5% and d 27.8%. At turn 1, d is the most chosen at 34.8%. This is either a position effect or a systematic difference in how the four candidates were generated. A model that only sees the texts cannot pick up a pure position effect.
- Shared questions. 1,030 English first prompts are pregenerated, and each was shown to a median of 31 annotators. Annotators usually got different responses for the same prompt, though. Counting a question as the same prompt with the same four responses, there are 4,288 distinct English first-turn questions. Most were answered by one annotator, but 602 were answered by 20 to 38 annotators each. Only these 602 can be asked to many users in identical form, which matters for the fixed questionnaire (H1b).
- Later turns depend on the annotator. From turn 2 on, prompts are written by the annotator, so those comparisons are specific to one person. `prompt` holds only the current turn's message. To include the earlier context, use the rows with the same `conversation_id` and a smaller `turn`.
- Missing turns. 609 conversations are missing a turn in the middle (for example, turn 3 answered but turn 2 has no recorded choice). One comparison has an empty prompt.
- Fewer than four candidates. 649 comparisons have 2 or 3 non-empty responses (`n_responses`), and the choice model has to handle them.
- Language belongs to the conversation. 13 annotators have conversations in more than one language, so select on `lang` rather than on the annotator.
- Text length. Responses have a median of 99 words. The 90th percentile is 226 words and the 99th is 406. Prompts have a median of 15 words. multilingual-e5-large reads at most 512 tokens, so the longest prompt and response pairs (around 1%) will be cut.
- The pre-analysis plan says 3,196 annotators. That is the v1.0 count. The comparison count of 233,319 matches.
