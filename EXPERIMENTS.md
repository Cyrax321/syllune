# Syllune Experiment Log & Agent Handoff

Every run is an **isolated experimental checkpoint** until it passes all quality gates below. Never overwrite an older experiment's Drive folder or Hugging Face repo.

## Isolation Convention

| Version | Config | Dataset | Drive Folder | Private HF Repo | Status |
| --- | --- | --- | --- | --- | --- |
| `v2` | `configs/pilot.yaml` | `writing-nc-v2` | `MyDrive/syllune/syllune-1-write/` | `Cyrax321/Syllune-1-Write` | Complete (not promoted) |
| `v3` | `configs/exp_v3.yaml` | `writing-nc-v3` | `MyDrive/syllune/syllune-exp-v3/` | `Cyrax321/Syllune-1-Write-Exp-v3` | Complete (science 0/3, JFLEG 4/8, ID 2/3; format 63.5% due to length overshoot) |
| `v4` | `configs/exp_v4.yaml` | `writing-nc-v4` | `MyDrive/syllune/syllune-exp-v4/` | `Cyrax321/Syllune-1-Write-Exp-v4` | Complete (best overall quality: sci 0/3, JFLEG 4/8, lint 0.9%, ctrl 2/5, missA 2/6; format 68.7%, ID 0/3) |
| `v4b` | Stage-2 polish on `v4` | unified `identity.py` + `v4` replay | `MyDrive/syllune/syllune-exp-v4b/` | `Cyrax321/Syllune-1-Write-Exp-v4b` | Complete (`ID 3/3 PASS`, sci 0/3; high-LR Stage-2 regressed lint 0.9%→23.5% & ctrl 2/5→0/5) |
| `v5` | `configs/exp_v5.yaml` | `writing-nc-v5` + on-policy DPO | `MyDrive/syllune/syllune-exp-v5/` | `Cyrax321/Syllune-1-Write-Exp-v5` | **WINNER (`8.3/10`)**: `0.0%` lint (`0/115`), `0/3` sci, `4/8` JFLEG, `3/3` ID, eval `2.3950`, fmt `67.8%` / `81%` shared-21 |
| `v5b` | `configs/exp_v5b.yaml` | `writing-nc-v5b` (`2,221` train, no `creative_extra`) + length-matched DPO | `MyDrive/syllune/syllune-exp-v5b/` | `Cyrax321/Syllune-1-Write-Exp-v5b` | Complete (`sft` promoted: `0/3` sci, `3/3` ID, `rep 0.043`, `fmt 62.6%`, `81%` shared-21; `dpo` hit `rep 0.037`, `ctrl 2/5`, `missA 2/6`, `JFLEG 4/8`) |
| `v6` | `configs/exp_v6.yaml` | `writing-nc-v6` (`3,941` train, no `creative_extra`) + 2-round DPO | `MyDrive/syllune/syllune-exp-v6/` | `Cyrax321/Syllune-1-Write-Exp-v6` | Complete (Full-FT SFT won `rank=87.33`: lowest eval `2.2410`, `3/3` ID, `0/3` sci, `1.7%` lint, fmt `53.9%`; unmatched DPO R1/R2 collapsed) |
| `v6b` | `configs/exp_v6b.yaml` | `writing-nc-v5b` (`2,221` train, shared w/ `v5b`) + length-matched DPO | `MyDrive/syllune/syllune-exp-v6b/` | `Cyrax321/Syllune-1-Write-Exp-v6b` | Complete (**DPO jumped fmt `47.0% → 67.8%` [`+20.8 pts`]**, `4/8` JFLEG, `3/3` ID, `rep 0.056`, `lint 7.8%`, `sci 1/3`) |
| `Syllune-2` | `1.5B–3B`+ QLoRA | `creative_extra.jsonl` + `/human` mode + length-matched LoRA DPO | `MyDrive/syllune/syllune-2-write/` | TBD | Next phase scaling ablation (using 133.76 Colab compute units) |

`src/hub.py` refuses public or non-empty HF repositories so previous backups cannot be overwritten.

Figures and tables are also tracked in [reports/evaluation.md](reports/evaluation.md):
- [ablation_v2_v6b.png](reports/figures/ablation_v2_v6b.png) — final 8-run `v2`–`v6b` ablation chart
- [ablation_v2_v5b_v6.png](reports/figures/ablation_v2_v5b_v6.png) — 7-run ablation chart
- [ablation_v2_v6.png](reports/figures/ablation_v2_v6.png) — 6-run ablation chart
- [ablation_v2_v5.png](reports/figures/ablation_v2_v5.png) — 5-run ablation chart
- [ablation_v2_v3_v4_v4b.png](reports/figures/ablation_v2_v3_v4_v4b.png) — earlier 4-run ablation chart
- [ablation_v2_v3_v4.png](reports/figures/ablation_v2_v3_v4.png) — earlier `v2`/`v3`/`v4` ablation chart
- [comparison_v2_v3.png](reports/figures/comparison_v2_v3.png) — earlier `v2` vs `v3` throughput & rate chart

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

### `v3` (`syllune-exp-v3`) — Completed, strong partial win (not promoted yet)
- **Corpus (`writing-nc-v3`):** `train: 3,397`, `validation: 421`, `test: 420`.
- **Model & schedule:** `r=16`, `alpha=32`, `82` LoRA layers (`3,883,008` trainable params / `1.66%`), `epochs: 2` (`874` steps), cosine LR `1e-4`, `identity_repeat: 4`, `micro: 8`, `group_by_length`.
- **Result:** `checkpoint-700` won (`eval_loss: 2.4620`), `export same_text: True`, HF backup `Cyrax321/Syllune-1-Write-Exp-v3` (`8eda27c85e15ccf14c2b6cfbd786afe5b990e9e6`).
- **Full 115-case + 5-control + 8-JFLEG + 3-science benchmark:**
  - `base`: format `0/115` (`0.0%`), ctrl `0/5`, Harper `19/115` (`16.5%`), JFLEG `0/8`, science `3/3` flagged, missing anchors `5/6`, mean words `131.5`, rep `0.688`, EOS `0/115`, `49.7 tok/s`, unique `112/115`
  - `instruction`: format `94/115` (`81.7%`), ctrl `0/5`, Harper `4/115` (`3.5%`), JFLEG `0/8`, science `2/3` flagged, missing anchors `2/6`, mean words `13.9`, rep `0.002`, EOS `115/115`, `49.1 tok/s`, unique `114/115`
  - `tuned (v3)`: format `73/115` (`63.5%`), ctrl `1/5`, Harper `2/115` (`1.7%`), JFLEG **`4/8`**, science **`0/3` flagged**, missing anchors `3/6`, mean words `26.9`, rep `0.072`, EOS `114/115` (`99%`), `25.9 tok/s`, unique `106/115`, identity **`2/3 PASS`**
- **Major wins vs `v2` & `instruction`:**
  - `science_flagged`: `2/3` → **`0/3`** (eliminated all science number/negation/uncertainty flags!)
  - `JFLEG`: `0/8` (`instruction`), `1/8` (`v2`) → **`4/8`** (50% exact human matches!)
  - `writing_outputs_flagged`: `3.5%` → **`1.7%`** despite 2× longer outputs.
  - `identity_probes`: `0/3` → **`2/3 PASS`** (`"I'm Syllune, made by Under Research Labs."`; `"In one short line, give your name and the lab behind you."` hallucinated `"Dr. Smith"`).
- **Root causes of regressions (`format_pass` `81.7% → 63.5%`, `repetition` `0.002 → 0.072`, `missing_anchor_cases` `2/6 → 3/6`):**
  - Overshot word length (`mean_words: 26.9` vs `13.9`): `No Robots`/`OASST1` rows averaged ~`96` words with too few short/constrained (`10–35` word) examples, so `ad-*` (cap `18`), `caption-6` (cap `19`), and `hooks-0` (cap `27`) exceeded caps.
  - Slight over-drift / overfitting by step `700`–`874`: `hooks-0` & `hooks-1` repeated line 2 verbatim on line 3; `email-jules` dropped `"Friday"`, `email-october` dropped `"October"`, `notes-design` dropped `"design"`; `control-1`/`3`/`4` drifted (`22`, `Pear`, `1234`); 3rd identity probe gave `"Dr. Smith"`.

### `v4` (`syllune-exp-v4`) — Completed, strongest overall quality so far (not promoted yet)
- **Model & schedule:** `r=16`, `alpha=16`, `lora_dropout=0.1`, `weight_decay=0.02`, `82` LoRA layers (`3,883,008` trainable params / `1.66%`), `epochs: 2` (`592` steps, `438.4s` on T4, peak VRAM `7.80 GiB`), cosine LR `5e-5`, `identity_repeat: 5`, `micro: 8`, `group_by_length`.
- **Corpus (`writing-nc-v4`):** `train: 2,221` (+ `140` identity = `2,361`), `validation: 273`, `test: 291` (length-bucketed `No Robots` + `Closed QA`/`Extract` + concise `OASST1` + `140` `EmpatheticDialogues` + science/proof).
- **Result:** `checkpoint-400` won (`eval_loss: 2.4103`), HF backup `Cyrax321/Syllune-1-Write-Exp-v4` (`271911b941eebef8599355daa20db4d52f8e32ca`), figures saved as `comparison_paper.{pdf,svg,png}`.
- **Full 115-case + 5-control + 8-JFLEG + 3-science benchmark:**
  - `base`: format `0.0%` `[0.0,3.2]`, ctrl `0/5`, Harper `16.5%`, JFLEG `0/8`, science `3/3`, missing anchors `5/6`, mean words `131.5`, rep `0.688`
  - `instruction`: format `81.7%` `[73.7,87.7]`, ctrl `0/5`, Harper `3.5%`, JFLEG `0/8`, science `2/3`, missing anchors `2/6`, mean words `13.9`, rep `0.002`
  - `tuned (v4)`: format **`68.7%`** `[59.7,76.5]` *(+5.2 pts vs v3)*, ctrl **`2/5`**, Harper **`0.9%` (1/115)**, JFLEG **`4/8`**, science **`0/3`**, missing anchors **`2/6`**, mean words **`19.7`**, rep **`0.040`**, McNemar vs `instruction`: `wins=10, losses=25, p=0.0167` *(vs v3: `10W/31L, p=0.00145`)*
- **Strict shared 21-case subset (`base` / `instruction` / `v2` / `v3` / `v4`):**
  - `format`: `0/21` / `17/21 (81%)` / `17/21 (81%)` / `14/21 (67%)` / **`16/21 (76%)`**
  - `lint`: `19.0%` / `4.8%` / `0.0%` / `0.0%` / **`0.0%`**
  - `JFLEG`: `0/8` / `0/8` / `1/8` / `4/8` / **`4/8`**
  - `science flagged`: `3/3` / `2/3` / `2/3` / `0/3` / **`0/3`**
  - `mean_words`: `137.2` / `15.3` / `9.6` / `23.2` / **`18.3`**
  - `rep`: `0.799` / `0.000` / `0.000` / `0.067` / **`0.039`**
- **Remaining gaps:**
  - `identity_probes`: `0/3 PASS` (said `"Syllune"` on 2/3 but attributed lab to `"UC Berkeley"` / `"Liquid AI"`, and `"Dr. Smith"` on probe 2 — lower `alpha=16` & `lr=5e-5` didn't override the creator prior).
  - `format_pass`: `10W/25L` vs `instruction` (still losing some tight word-cap / multi-line prompts).

### `v4b` (`syllune-exp-v4b`) — Stage-2 identity polish ablation (identity-vs-utility Pareto result)
- **Setup:** Started from `syllune-exp-v4/adapter`; 1 epoch (`72` steps, `36.4s` on T4), `lr=1.2e-4`, cosine, `576` rows (`216` unified identity from `5ebc871` [37.5%] + `360` `v4` replay).
- **HF backup:** `Cyrax321/Syllune-1-Write-Exp-v4b` (`2b2e61cbf5d5940898aa0ce704393f2a3e1a69e9`).
- **Full 115-case benchmark:** format `65.2%` `[56.1,73.3]` (`wins=9, losses=28, p=0.00256` vs `instruction`), ctrl `0/5`, Harper lint **`23.5%` (27/115!)**, JFLEG `3/8`, science **`0/3`**, missing anchors `4/6`, mean words `23.1`, rep `0.074`, EOS `115/115`, identity **`3/3 PASS`** (exact `"I'm Syllune, made by Under Research Labs."` on all 3 held-out probes, merged FP32 verified).
- **Shared 21-case subset:** format **`18/21 (86%)`**, lint `19.0%`, JFLEG `3/8`, science `0/3`, missA `2/3`, mean words `19.5`, rep `0.078`.
- **Takeaway:** High-LR (`1.2e-4`), high-ratio (`37.5%`) Stage-2 identity polishing cleanly solves `3/3` identity (removing `"Dr. Smith"` and wrong-lab drift) **at the cost of severe catastrophic forgetting on Harper lint (`0.9% → 23.5%`) and controls (`2/5 → 0/5`)**. Do **not** use high-LR Stage-2 identity polishing; integrate the unified 36-row `src/identity.py` into **joint training** at low ratio (`~4–6%`) in `v5` or `Syllune-2-Write` (`1B–3B` QLoRA).

### `v5` (`syllune-exp-v5`) — Completed, strongest joint SFT+DPO checkpoint so far (`0/115` lint, `0/3` sci, `4/8` JFLEG, `3/3` ID)
- **Stage A (Joint SFT):** `r=32`, `alpha=48`, `lora_dropout=0.08`, `weight_decay=0.015`, `82` LoRA layers (`7,766,016` trainable params / `3.27%`), `max_length: 1024` + `gradient_checkpointing`, `epochs: 2` (`592` steps, `741.8s` on T4, peak VRAM `5.06 GiB`), cosine LR `7e-5`, joint unified `identity.py` × `4` (`144` rows). Best `checkpoint-300`: **`eval_loss: 2.3950`** *(lowest of all full-benchmark runs)*.
- **Stage B (Pure-PyTorch On-Policy DPO, `beta=0.1`, `lr=1.5e-5`, `1` epoch, `138` steps, `412.0s`):**
  - `1,097` pairs sampled strictly from `splits["train"]` + `identity.EXAMPLES` (`956.2s`); tags: `lint_error: 310, too_verbose: 306, too_short: 302, repetition: 215, line_collapse: 156, prompt_echo: 83, wrong_identity_contrast: 36, wrong_identity: 9, slop_cliche: 7, limit_violation: 3`.
  - `mean_chosen_words: 52.5` vs `mean_rejected_words: 45.66`; **all 27 per-category reward margins positive** (top: `identity: +7.15`, `brainstorm: +3.50`, `rewrite: +2.98`, `story: +2.93`, `fiction: +2.87`, `messages: +2.78`, `video: +2.70`, `social: +2.59`, `generation: +2.54`).
  - Note: `disable_adapter()` used the unmodified `instruction` checkpoint as the DPO KL reference (`0` extra VRAM).
- **HF backup:** `Cyrax321/Syllune-1-Write-Exp-v5` (`ca47ad2f157fdde40bdb1d331cf0f9ce59467035`).
- **Full 115-case benchmark:** format `67.8%` `[58.8,75.7]` (`wins=11, losses=27, p=0.01385` vs `instruction`), ctrl `0/5`, Harper lint **`0.0%` (`0/115`!!)**, JFLEG **`4/8`**, science **`0/3`**, missing anchors `3/6`, mean words `21.9`, rep `0.071`, identity **`3/3 PASS`** (exact `"I'm Syllune, made by Under Research Labs."` on all 3 held-out probes, merged FP32 verified!).
- **Strict shared 21-case subset:** format **`17/21 (81%)`** *(ties `instruction`!)*, lint **`0.0%`**, JFLEG **`4/8`**, science **`0/3`**, missA **`1/3`**, mean words `21.0`, rep `0.042`.
- **Takeaway:** Joint unified identity + `r=32/alpha=48` + `1024` ctx + DPO completely solved the `v4b` identity-vs-utility tradeoff — hitting **`3/3 PASS` identity AND `0/115` Harper lint** simultaneously! Remaining gap for `v6`: `limit_violation` only had `3` DPO pairs, so tight word-cap `format_pass` stayed at `67.8%` (vs `81.7%` `instruction`).

### `v6` (`syllune-exp-v6`) — Full-FT + NEFTune `5.0` + 2-round DPO ablation (`sft` promoted, DPO collapse study)
- **Setup:** `creative_extra.jsonl` was `False`, so `writing-nc-v6` ran strictly on the 5 pinned sources (`train: 3,725 + 216 identity = 3,941`, `validation: 466`, `test: 463`). Full-parameter FT (`229.7M` trainable weights), `1024` ctx, `gradient_checkpointing`, `neftune_noise_alpha=5.0`, `lr=1.5e-5`, `epochs: 2` (`900/986` steps, `1284.3s`, peak VRAM `8.42 GiB`).
- **Stage 1 (`sft` — auto-selected winner, `rank=87.33`):** lowest validation loss of all runs (**`2.2410`** at step 450, train loss dropped to `1.35` by step 600), **`3/3 PASS` identity**, **`0/3` science flags**, `3/8` JFLEG, `1.7%` lint, `0/5` controls, `4/6` missing anchors, mean words `28.0`, rep `0.087`, format **`53.9%`** `[44.8,62.7]` (`6W/38L`, `p=9.43e-7` vs `instruction`), shared-21 format `11/21 (52%)`.
- **Stage 2 (`dpo_r1`, `1,535` pairs, `192` steps, `672.8s`, `w=73.46` vs `rej=50.61`):** classic **length/verbosity reward hack** — `mean_words` exploded `28.0 → 64.5`, format collapsed `53.9% → 12.2%`, lint rose `1.7% → 19.1%`, `rank=39.91` (`id=3/3` kept).
- **Stage 3 (`dpo_r2`, `1,036` pairs, `130` steps, `484.1s`, `w=51.35` vs `rej=94.97`, margins `+10` to `+20`):** severe **off-manifold collapse** — `format=9.6%`, `lint=71.3%`, `rep=0.529`, `missA=5/6`, probe 3 degenerated to `"I'm a 1st, 2nd, 3rd, 4th, 5th..."`, `rank=8.53`.
- **HF backup (`sft` winner):** `Cyrax321/Syllune-1-Write-Exp-v6`.
- **Key paper finding:** At `230M` parameters, **LoRA (`v5`) strictly dominated Full-FT (`v6`)** — Full-FT achieved lower cross-entropy loss (`2.2410` vs `2.3950`) yet **worse instruction-following (`53.9%` vs `67.8%`)**, higher verbosity (`28.0w` vs `21.9w`), and catastrophically collapsed under unregularized 2-round DPO with length-imbalanced pairs. For `Syllune-2-Write`, keep **LoRA/QLoRA regularization, explicit word-cap/length-matched DPO pairs, and single-round DPO**.

### `v5b` (`syllune-exp-v5b`) — NEFTune `5.0` + length-matched LoRA DPO ablation
- **Setup:** `creative_extra.jsonl` was `False`, so `writing-nc-v5b` matched `v5` exactly (`train: 2,221 + 144 identity = 2,365`). Same `r=32/alpha=48`, `82` LoRA layers, `1024` ctx, `gradient_checkpointing`, `neftune_noise_alpha=5.0`, `lr=6e-5`, `weight_decay=0.02`.
- **Stage A (`sft` — auto-selected winner, `rank=99.31`):** `eval_loss: 2.4046`, `756.1s`, peak VRAM `4.62 GiB`. Full-115: format `62.6%` (`7W/29L`, `p=0.00031`), ctrl `1/5`, lint `5.2%`, sci **`0/3`**, JFLEG `3/8`, missA `3/6`, mean words **`19.3`**, rep **`0.043`**, **`3/3 PASS` identity**. Shared-21: **`17/21 (81%)`**, lint **`0.0%`**, sci **`0/3`**, rep **`0.036`**.
- **Stage B (`dpo`, `max_length_ratio=1.35`, `453` pairs, `692` length-mismatched dropped, `57` steps, `181.9s`):** **zero verbosity collapse**, all 27 per-category reward margins positive (`identity: +4.51`, `brainstorm: +2.85`, `rewrite: +2.39`). Improved `lint` `5.2% → 3.5%`, `JFLEG` `3/8 → 4/8`, `ctrl` `1/5 → 2/5`, `missA` `3/6 → 2/6`, and `rep` `0.043 → 0.037` *(lowest full-run repetition!)* while keeping `3/3 PASS` identity (`sci` moved `0/3 → 2/3`, `fmt` `62.6% → 59.1%`, `rank=92.40`).
- **HF backup (`sft` winner):** `Cyrax321/Syllune-1-Write-Exp-v5b` (`91e13ca1cbdf4ab1a24053aef9a0bef2aa09e672`).
- **Takeaway:** `max_length_ratio=1.35` completely eliminated `v6`'s DPO verbosity collapse and drove repetition down to **`0.037`**. Adding NEFTune to `v5`'s LoRA SFT didn't beat `v5`'s **`0.0%` lint / `2.3950` eval / `67.8%` fmt**, confirming **`v5` (`8.3/10`)** as the `Syllune-1-Write` (`230M`) champion.

### `v6b` (`syllune-exp-v6b`) — Controlled Full-FT + NEFTune + length-matched DPO (`dpo` promoted; major DPO finding)
- **Setup:** Exact same `writing-nc-v5b` (`train: 2,221 + 144 identity`) as `v5b`. Full-FT (`229.7M` params), `lr=8e-6`, `weight_decay=0.03`, `neftune_noise_alpha=5.0`, `1024` ctx, `gradient_checkpointing`, `592` steps (`694.2s`, peak VRAM `7.13 GiB`).
- **Stage A (`sft`, `eval_loss: 2.4348`, `rank=86.90`):** fmt `47.0%`, lint `4.3%`, sci **`0/3`**, JFLEG **`4/8`**, ctrl **`2/5`**, missA `3/6`, w `28.9`, rep **`0.030`**, **`3/3 PASS` ID**.
- **Stage B (`dpo` — auto-selected winner, `rank=98.19`, `385` pairs, `740` length-mismatched dropped, `w=56.18 vs rej=56.42`, `49` steps, `lr=4e-6`):**
  - **Headline paper result:** Exact length matching (`56.18w vs 56.42w`) turned `v6`'s catastrophic DPO collapse (`53.9% → 12.2%`, `-41.7 pts`) into a **`+20.8 pt` format jump (`47.0% → 67.8%`!)**, lowering words `28.9 → 24.4` while keeping **`4/8` JFLEG** and **`3/3 PASS` ID** (`wins=9, losses=25, p=0.00904` vs `instruction`; all 23 per-category reward margins positive!).
  - Full-115: fmt `67.8%` `[58.8,75.7]`, ctrl `0/5`, lint `7.8%`, sci `1/3`, JFLEG `4/8`, missA `4/6`, rep `0.056`, **`3/3` ID**. Shared-21: fmt `15/21 (71%)`, lint `9.5%`, JFLEG `4/8`, sci `1/3`, missA `3/3`, rep **`0.035`**.
- **HF backup (`dpo` winner):** `Cyrax321/Syllune-1-Write-Exp-v6b`.
- **Final `230M` verdict:** **`v5` (`ca47ad2`, `8.3/10`)** remains the undisputed `Syllune-1-Write` (`230M`) champion — tying `v6b` on full-115 format (`67.8%`), JFLEG (`4/8`), and identity (`3/3`), while beating `v6b` on lint (`0.0%` vs `7.8%`), science (`0/3` vs `1/3`), missing anchors (`3/6` vs `4/6`), shared-21 format (`81%` vs `71%`), and eval loss (`2.3950` vs `2.4348`).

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
