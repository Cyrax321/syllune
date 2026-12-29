# Syllune Experiment Log & Agent Handoff

Every run is an **isolated experimental checkpoint** until it passes all quality gates below. Never overwrite an older experiment's Drive folder or Hugging Face repo.

## Isolation Convention

| Version | Config | Dataset | Drive Folder | Private HF Repo | Status |
| --- | --- | --- | --- | --- | --- |
| `v2` | `configs/pilot.yaml` | `writing-nc-v2` | `MyDrive/syllune/syllune-1-write/` | `Cyrax321/Syllune-1-Write` | Complete (not promoted) |
| `v3` | `configs/exp_v3.yaml` | `writing-nc-v3` | `MyDrive/syllune/syllune-exp-v3/` | `Cyrax321/Syllune-1-Write-Exp-v3` | Ready / in progress on Colab T4 |
| `v4+` | `configs/exp_vN.yaml` | `writing-nc-vN` | `MyDrive/syllune/syllune-exp-vN/` | `Cyrax321/Syllune-1-Write-Exp-vN` | Planned |

`src/hub.py` refuses public or non-empty HF repositories so previous backups cannot be overwritten.

## Ready-to-Ship Quality Bar (Promotion Gates)

Promote a checkpoint only when it beats `LiquidAI/LFM2.5-230M` (`instruction`) on the **full 128-case benchmark** (`FULL_BENCHMARK = True`):

1. **Format & completeness:** strictly beats `instruction` on multi-line tasks (`thread`, `hooks`, `video`, `titles`) with no single-line prompt echoing.
2. **Factual & science fidelity:** preserves numbers, negations, qualifiers, and anchors (`science_flagged` and `missing_anchor_cases` down to `0` or strictly better than `instruction`).
3. **Controls:** keeps instruction-following sharp (`5/5` on control checks).
4. **Human, non-slop voice:** preferred over `instruction` in `blind.json`, low Harper flags **without** collapsing `mean_words`, zero generic AI clichés.
5. **Identity:** `3/3 PASS` on the held-out `PROBES` in `src/identity.py` (`Syllune` / `Under Research Labs`).

## Run History

### `v2` (`syllune-1-write`) — Completed, rejected for promotion
- **Model:** `LiquidAI/LFM2.5-230M` (230M), LoRA `r=8`, `alpha=16`, `["q_proj", "v_proj"]` (`12` modules, `172,032` trainable params / `0.075%`), `1` epoch (`129` steps, `99.4s` on T4), linear LR `1e-4`.
- **Result:** `checkpoint-126` won (`eval_loss: 2.3339`), `export: True`, HF backup `Cyrax321/Syllune-1-Write` (`70180fa6b97e79c65b73d80847fc62953b269f34`).
- **Quick 21-case screen:**
  - `base`: format `0/21`, Harper `4`, JFLEG `0/8`, science `3/3`, missing anchors `3/3`, mean words `82.19`, rep `0.691`, EOS `0/21`
  - `instruction`: format `17/21`, Harper `1`, JFLEG `0/8`, science `2/3`, missing anchors `1/3`, mean words `15.33`, rep `0.0`, EOS `21/21`
  - `tuned`: format `17/21`, Harper `0`, JFLEG `1/8`, science `2/3`, missing anchors `1/3`, mean words `9.62`, rep `0.0`, EOS `21/21`
- **Root causes of failure:**
  - Collapsed multi-line outputs (`thread-2`, `hooks-4`, `video-5`, `titles-24`) to 1-line prompt echoes; dropped `"gloves"` (`notes-gloves`), `"82 participants"` + `"did not establish causality"` (`science-0`), and `"may reflect sampling variation"` (`science-1`).
  - Cause 1: `writing-nc-v2` had ~50% short/near-copy rows (`390` EmpatheticDialogues + `162` proof/edit + `71` titles) and only `2` video tasks.
  - Cause 2: only `12` attention layers adapted (none of `out_proj`, `k_proj`, `in_proj`, or SwiGLU `w1`/`w2`/`w3`).
  - Cause 3: `24` identity rows seen once across 1 epoch → `0/3` identity probes passed.

### `v3` (`syllune-exp-v3`) — Ready in `main`
- **Corpus (`writing-nc-v3` in `src/corpus.py`):** same 5 pinned SHA-256-verified Hub sources, no unreviewed licenses.
  - Expanded `No Robots` (`Generation`, `Brainstorm`, `Rewrite`, `Summarize`, `Chat`, 12–200w, AI-slop regex filtered): ~3,460 rows (`75.5%` multi-line, avg ~96 words).
  - Expanded `OASST1` (non-synthetic, reviewed, rank-0, quality ≥ 0.6, 12–180w, cap `500`).
  - Downsampled `EmpatheticDialogues` (`talk`): `390 → 120` richer turns (≥ 8 words).
  - Kept `11` NeuML LinkedIn, `141` arXiv science `title`/`edit`, `92` `proof`.
  - Saves exact snapshot to `MyDrive/syllune/data/writing-nc-v3.jsonl` for reproducible resume.
- **Model & schedule (`configs/exp_v3.yaml`):**
  - `target_modules`: `["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]` (`82` LoRA layers, `r=16`, `alpha=32`, **`3,883,008` trainable params / `1.66%`**).
  - `epochs: 2`, `lr: 1e-4`, `lr_scheduler: cosine`, `warmup_steps: 0.05`, `weight_decay: 0.01`, `patience: 3`, `interval: 100`, `identity_repeat: 4`, `max_new_tokens: 160`.
  - T4 throughput optimizations: `micro: 8` (`grad_accum: 1`, effective batch `8`), `eval_batch: 16`, `group_by_length: true`, `adamw_torch_fused` on CUDA, `pin_memory=True`, `num_workers=2`, `pad_to_multiple_of=8`, `cudnn.benchmark=True`.
- **Evaluation:** `FULL_BENCHMARK = True` (115 writing + 5 controls + 8 JFLEG + 3 science).

## Technical Gotchas (Do Not Regress)
- **`torchao` incompatibility in Colab (`peft==0.19.0`):** Colab ships `torchao==0.10.0`, which causes `peft.import_utils.is_torchao_available()` to raise `ImportError`. Both `train_syllune.ipynb` cell 5 (uninstall + `importlib.invalidate_caches()` + `cache_clear()`) and `src/training.py` / `src/export.py` (`disable_incompatible_torchao`) guard this.
- **`transformers==5.5.4` `TrainingArguments`:** `group_by_length=True` was removed! Use `train_sampling_strategy="group_by_length"`. Also `warmup_ratio` is deprecated; use float `warmup_steps` (e.g. `0.05`).
- **Fast dedup in `src/corpus.py` & `src/data.py`:** Never call `np.stack` in a loop or run `difflib.SequenceMatcher` on unfiltered 64-bin char-histogram collisions over ~4,500+ paragraph rows (it stalls 15+ min). Keep the pre-allocated histogram + word-overlap prefilter before `SequenceMatcher` (~1.6s total).
- **Local Mac disk:** Check `df -h` before local downloads or model exports; keep training on Colab GPU.
- **Resume / zero data loss:** `training.Seal()` writes SHA-256-verified `complete.json` per checkpoint (retaining latest 3). `run.json` locks `sha`, `config`, `data`, `profile`, `frameworks`, `gpu`, `full`. Re-running with the original `SHA` auto-resumes from the latest valid Drive checkpoint.

## Next-Round Ideas (`v4+`, after reading `v3` results)
- DPO / preference tuning (real human draft vs AI-slop / truncated draft) if SFT still sounds generic or drops caveats.
- Targeted science paraphrasing pairs that explicitly keep numbers, negations, and hedging (`may`, `might`, `did not establish`, `associated with`).
- Additional verified multi-line social/video/thread formats.
- Re-check `base` vs `instruction` vs `vN` side-by-side on `blind.json` before promoting any checkpoint.
