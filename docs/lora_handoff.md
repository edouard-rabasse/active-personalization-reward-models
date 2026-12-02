# LoRA reward model: handoff

Branch: `lora-reward-model`, cut from `main` at `f59d79c` (PR #9, S1). Sections 1–6 are the spec written before the work; **section 7 is what was done, the results and every deviation from that spec.**

The plan's extension: "a LoRA fine-tuned reward model on Qwen (0.5B–1.5B) in place of the frozen encoder, then rerun H1". The instructor made it committed work (`review.md`).

## 1. Decisions taken (2026-12-01)

| Question | Decision |
|---|---|
| How it plugs in | **Factor head, then swap the encoder.** Train Qwen + LoRA end to end with the same personalized loss as the shared model (`z = A h`, one `w_u` per train user, slot intercepts). Freeze it, encode every candidate to `h`, then rerun `fit-shared-model` (K and lam chosen on dev) and `run-selection` on `h`, unchanged. Only the encoder differs from e5, so H1 with LoRA is a clean comparison against H1 with e5. |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (hidden size 896, 24 layers). Input through the chat template: user turn = prompt, assistant turn = response. |
| Evaluation | `run-selection` on **dev** for the two new variants (`lora`, `lora_slots`), show the results, and run **test only after review**, once per variant. |
| Compute | Not this machine (perdrix: the A5000 runs another user's job, 17 GB / 100%; the Slurm partition `SallesInfo` has no GPUs and a 2 h limit). The user is switching machines. |

Defaults (change them if there is a reason; each is a free choice, not in the plan):

- LoRA rank 16, alpha 32, dropout 0.05, on every linear layer (`q,k,v,o,gate,up,down_proj`). The embeddings and the final norm stay frozen.
- Pooling: hidden state of the **last token** (the `<|im_end|>` that closes the assistant turn), after the final RMSNorm (`hidden_states[-1]`). That is the usual reward-model readout for a causal LM.
- Max 512 tokens per candidate. Truncate the **response** on the right, then put the closing token back so the readout position is always the same token.
- Training head: K = 8 (the K that e5 selected) and slot intercepts, so the LoRA learns content and not position. The head is thrown away after training, so its K does not constrain the refit, which searches K ∈ {4, 8, 16} again.
- 1 epoch over the train comparisons, AdamW, lr 1e-4 for the LoRA and 1e-3 for the head, cosine schedule with 3% warmup. Effective batch 32 comparisons (128 sequences), bf16, gradient checkpointing.
- Monitor and early-stop on **dev** comparisons only (mean log-likelihood of the shared mean `w_bar`, on a fixed subset of about 2000 dev comparisons, every ~200 steps). Keep the best adapter.
- Seeds fixed in code (data order, LoRA init, head init, dropout).

## 2. Facts to know before starting

Data (English, from `load_splits()`, verified on 2026-12-01):

- Comparisons per group: train 53,202 · dev 8,199 · test 18,077 (79,478 in total, all with 4 candidates). There are 911 train users.
- Candidates to encode: 213k for training, 318k in total for the refit and the selection (only the English split comparisons; R2 is out of scope with LoRA).
- e5 token length of a candidate: median 172, p90 320, p99 640, max 10,354. Qwen's tokenizer gives similar counts; 512 tokens truncates about 2%.
- Eligible held-out users (≥ 30 per side): 76 dev, 161 test. `fit-shared-model` scores on 129 dev users (≥ 1 per side).

Where the e5 results stand (clean answers, AUC differences, Holm p):

| | dev acc H1 | dev ll H1 | test acc H1 | test ll H1 |
|---|---|---|---|---|
| base | +0.0037 (p 0.89) | +0.0068 (0.017) | +0.0029 (0.35) | +0.0064 (<0.001) |
| slots | +0.0067 (0.011) | +0.0067 (0.016) | +0.0021 (1.0) | +0.0056 (<0.001) |

H1b (D-optimal vs disagreement) is null everywhere. Test accuracy: no adaptation 0.416, oracle 0.420 (base); 0.446 / 0.450 (slots). The oracle barely beats no adaptation, so **the bottleneck is the features**: with e5, users hardly differ along anything the model sees (see `docs/diagnostics_shared_model.md`; content only helps on turn 1, position bias dominates). That is what the LoRA is meant to fix. Read the result as "does a learned encoder make users more separable (bigger oracle gap) and does D-optimal then pull ahead of random".

## 3. Machine setup and gotchas

- **NFS quota is almost full**: 29.1 of 30 GB used on `/users/eleves-b`. The repo's `data/` (4.1 GB) is on it. The LoRA features are 79,478 × 4 × 896 float16 ≈ 570 MB, stored like e5 as (n, 4, d). They fit in the 1.6 GB left, but barely, and one rerun with a second adapter would fill it. Free space first, or set `ACTIVEPREF_DATA_DIR` to a local disk (that moves every cache, so copy `data/` there), or write the LoRA cache to a local disk and symlink it. Never write checkpoints with optimizer state to NFS; the adapter alone is about 20 MB.
- `HF_HOME=/Data/edouard.rabasse/.cache/huggingface` is a **local** disk of this machine. On another machine, set `HF_HOME` to its local disk; Qwen 0.5B is about 1 GB to download.
- If the new machine is another Polytechnique machine with the same NFS home, the repo, `data/` and this branch are already there. Otherwise, push the branch first (`git push -u origin lora-reward-model`) and run `uv run prepare-data` and `uv run embed --download` there (the e5 cache is still needed for the length baseline's token counts and for the e5 comparison).
- `peft` is not a dependency yet: `uv add peft`.
- Check free GPU memory before launching (`nvidia-smi`); the batch sizes above assume ≥ 16 GB. With less, halve the micro-batch and double the accumulation.
- Time on a free A5000 (estimates, not measured): about 1.5 h for one training epoch, 25–35 min to encode the 318k candidates, about 15 min per `fit-shared-model` variant, and the selection replay as before.

## 4. Implementation plan

Keep the style of the repo: pure functions plus a thin CLI, configs in `configs/*.toml`, fingerprints in `meta.json`, atomic saves, aggregates in `results/`, anything with annotator IDs in `data/`.

1. **`src/activepref/lora.py`** (new):
   - `candidate_chat_texts(comps)`: the chat-template text of every candidate, current turn only (same rule as e5: earlier turns would leak answers the replay has not asked).
   - `RewardEncoder`: Qwen + LoRA, `__call__(texts) -> (n, 896)` pooled hidden states. Its interface matches `E5Encoder`, so `embeddings.build` can reuse the sharding, longest-first batching and resume logic.
   - `train(...)`: minibatch version of `factor_model.fit_factor_model`'s objective: `logits = b_slot + (w_bar + D[u]) · (A h_j)`, cross-entropy, plus `lam/2 · (‖A‖² + ‖w_bar‖² + Σ‖D_u‖²) / n_train` per step. Center `h` within each comparison, as the shared model does. Training batches are drawn from **train users only**.
   - CLI `uv run train-lora` → adapter, head and `meta.json` (config, data revision, split sha, base model revision, best step, dev curve) under `data/lora/<tag>/`.
2. **Encode**: `uv run embed --encoder lora` (or a `encode-lora` entry point) writes a cache with the same files as the e5 one (`embeddings.npy`, `index.parquet`, `meta.json`) in `data/processed/ca-<rev>-v<PV>/lora-<adapter hash>-v1/`, for the English split comparisons only. Pin the Qwen revision as `MODEL_REVISION` is pinned for e5.
3. **Plumbing**: an `encoder` argument (`"e5"` by default) on `load_embeddings`, `choices._attach`, `load_choices` and `held_out_users`. Token counts (`n_tokens`, used by the length baseline) still come from the e5 cache. The default path stays bit-identical, and the existing tests must pass unchanged.
4. **Variants**: add `lora` and `lora_slots` to `shared_model.VARIANTS`, each with a config (`configs/shared_model_lora.toml`, `configs/shared_model_lora_slots.toml`, the same grids as e5) and an `encoder` key. `_inputs` must fingerprint the LoRA cache directory, so a model fitted on an old adapter is refused. `run-selection --variant lora` then writes `results/selection_lora/<group>/`.
5. **Tests**: a tiny random-init model (or a mocked encoder) on the synthetic CSV, covering pooling at the closing token, truncation keeping it, train/dev separation in training batches, the variant plumbing and the fingerprint check. Tests must not download Qwen.
6. **Comparison table**: e5 vs LoRA per variant (k = 0, oracle, AUC per strategy, H1 and H1b) next to the existing results, for the report.

Commands once it exists:

```bash
uv run train-lora                              # train users only, dev for early stopping
uv run embed --encoder lora                    # 318k candidates
uv run fit-shared-model --variant lora         # K, lam on dev
uv run fit-shared-model --variant lora_slots
uv run run-selection --group dev --variant lora
uv run run-selection --group dev --variant lora_slots
# review, then once each:
uv run run-selection --group test --variant lora
uv run run-selection --group test --variant lora_slots
```

## 5. Invariants (from CLAUDE.md, the ones the LoRA can break)

- The encoder is trained on **train users only**. Dev may be used for early stopping and hyperparameters. **No test comparison is ever used** in training, early stopping or the choice of anything.
- The replay never sees an unasked answer: features are computed per candidate, independently of choices, so this holds as long as the text is the current turn only.
- The sanity gate (dev accuracy > 25%) is checked again by `fit-shared-model`.
- Every seed is fixed in code.

## 6. Deviations and risks to state in the report

- The training loss, LoRA rank, pooling, chat template, truncation, the training K = 8, the learning rates and early stopping on dev are all our choices; the plan says only "LoRA fine-tuned reward model on Qwen 0.5B–1.5B".
- **Train users are seen twice.** The encoder was trained on their answers, then `A` and their `w_u` are refitted on the same answers. Their weights may look more spread out than a new user's really are, so the empirical-Bayes prior may be too wide. Check on dev: compare the gap between no adaptation and the oracle with e5's, and whether the MAP after k questions overshoots (log-likelihood dropping with k). If it does, a fix is to hold out a share of the train users from LoRA training and fit `A` and the prior on them only. That is a deviation, decided on dev, to report.
- The LoRA learns from position-free text, but users' slot-A habit (diagnostic F7) is in the labels. Slot intercepts during training soak it up; the `lora` (no intercepts) variant still refits without them, as e5's base variant does.

## 7. What was done (2026-12-01 → 02)

### Runs

- **Code.** `src/activepref/lora.py` (texts, truncation, readout, caches, `encode-lora`), `src/activepref/train_lora.py` (`train-lora`, with checkpoints and resume), `src/activepref/encoder_comparison.py` (`compare-encoders`), variants `qwen`, `qwen_slots`, `lora`, `lora_slots` in `shared_model.VARIANTS`, `encoder=` on the choices loaders. Tests: `tests/test_lora.py` (no download).
- **Languages (R2).** `ACTIVEPREF_LANG=<lang>` runs any command on that language's split; every output folder gets the suffix `_<lang>` (`splits.lang_suffix`). The e5 R2 (the pre-registered one) and the Qwen / LoRA variants ran for fr, it, pt and hi, with one adapter per language trained on that language's train users.
- **Truncation variant.** `ACTIVEPREF_LORA_CONFIG=configs/lora_len1024.toml` trains and encodes at 1024 tokens; its Qwen / LoRA results go to folders suffixed `_len1024`. Run for Hindi only.
- **Machines.** The Slurm partition has a 2 h limit and its controller went down on 2026-12-01; processes started outside Slurm die when the SSH session that started them closes. `scripts/lora_pipeline.sh <lang> <variants...>` runs every stage once (`.done` markers in `data/logs/<lang>/`), resumes training from its checkpoint, and resubmits itself under Slurm. Adapters and Qwen caches live on each node's local disk (`data/lora` → `/Data/...`); the venv must be node-local too (`UV_PROJECT_ENVIRONMENT`), or `uv` rebuilds the shared `.venv` from another node. Run the script from a node-local copy: replacing it on NFS while it runs kills the running copies at their next stage.
- **Nodes and GPUs.** English on an RTX A5000 (harpie), other languages on RTX 3090s (gardon pt, raie it, baudroie fr, thon hi, brochet hi at 1024). The device is in each adapter's `meta.json`.

### Results (clean answers; H1 = D-optimal − random, H1b = D-optimal − disagreement, per-user AUC, Holm p within each run)

Tables: `results/encoders*/<group>/comparison.csv`. English test (161 users):

| variant | acc k=0 | ll k=0 | ll oracle − k=0 | H1 acc | H1 ll | H1b ll |
|---|---|---|---|---|---|---|
| e5 base (the plan's) | 0.416 | −1.278 | 0.021 | +0.0029 (0.35) | **+0.0064 (<0.001)** | +0.0009 (0.30) |
| e5 slots | 0.446 | −1.255 | 0.019 | +0.0021 (1.0) | **+0.0056 (<0.001)** | +0.0004 (0.63) |
| qwen_slots (frozen) | 0.451 | −1.255 | 0.024 | +0.0006 (0.96) | +0.0012 (1.0) | −0.0003 (1.0) |
| lora_slots | **0.457** | **−1.241** | 0.023 | +0.0032 (0.13) | +0.0044 (0.12) | +0.0006 (0.59) |
| lora | 0.437 | −1.258 | 0.024 | +0.0035 (0.70) | +0.0039 (0.10) | +0.0003 (0.62) |

- The LoRA gives the best reward model (k = 0 and oracle), on dev and test. On dev its H1 on log-likelihood was significant (lora_slots +0.0094, p 0.004); **on test it is not** (p 0.12). H1 on log-likelihood holds on test with e5; H1 on accuracy (the pre-registered metric) does not, with any encoder. H1b is null everywhere.
- The oracle beats no adaptation by at most about 1 point of accuracy, which bounds what any selection rule can gain.
- "Train users seen twice" (section 6): no sign of it. The oracle gap with LoRA is larger than with e5 on dev (0.034 vs 0.021 in log-likelihood) and similar on test; log-likelihood does not drop with k.
- R2, test (60–72 users per language): D-optimal is ahead of random on log-likelihood in most runs (+0.001 to +0.005) but significant only in pt e5 slots (p 0.03) and hi qwen_slots at 1024 tokens (p 0.03), two of about thirty runs; nothing on accuracy. The LoRA improves the base model in fr and it, not in pt (e5 stays ahead) nor in hi at 512 tokens. Personalization gains nothing in Hindi, even with e5 (oracle ≈ k = 0).

### Deviations from sections 1–6 (all to state in the report)

- **Learning rates** 3e-5 (LoRA) and 1e-4 (head, `A`, `w_bar`, `b`), 1e-3 for the user offsets, chosen on 100-step trials with the dev monitor only. Micro-batch 4 comparisons (the GPU was shared), effective batch 32.
- **Warm start.** The head starts at the factor model fitted on the frozen-Qwen features of the train comparisons (that fit hit the float32 floor without converging).
- **No early stopping.** The dev monitor (MAP on the pool with the training head) is biased against any change, because the train offsets `D_u` go stale while the features move; it fell below step 0 in the trials while the train loss went down. We train one full epoch and keep the **last** adapter (`keep = "last"`); the best-on-monitor one is saved as `<tag>-best/` and was not used.
- **Same hyperparameters for every language**, taken from English (K = 8, lam = 10 for the training head, the learning rates); nothing was tuned per language.
- **Truncation at 512 Qwen tokens** cuts 1.8% of the English candidates but 7.3% (fr), 6.6% (it), 11.6% (pt) and 62% (hi). Hindi was rerun at 1024 tokens (21% cut); both are reported.
- **Refits.** Many `fit-shared-model` fits on Qwen / LoRA features stop with "NOT CONVERGED" (mostly small lam); the selection only keeps converged fits. K often lands on the edge of the grid (4 or 16), and the global model's lam on its edge (1).
- **Two GPU types** (A5000 for English, RTX 3090 for the other languages).
