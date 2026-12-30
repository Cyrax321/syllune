# Experimental Ablations (`v2` → `v3` → `v4` → `v4b` → `v5` → `v5b` → `v6` → `v6b`)

All trained checkpoints are isolated experimental runs stored privately on Google Drive and Hugging Face. Baseline metrics below were evaluated on Colab T4 (`torch 2.14.1+cu130`, `transformers 5.5.4`, `peft 0.19.0`, greedy decoding). **Overall `230M` winner: `syllune-exp-v5` (`8.3/10`).**

![Syllune Ablation Study: Base vs Instruction vs LoRA & Full-FT Iterations](figures/ablation_v2_v6b.png)

## Full Benchmark (Wilson 95% CI on `format_pass`)

| Model | N | Format pass (95% CI) | Controls | Harper lint | JFLEG exact | Science flagged | Missing anchors | Mean words | 3-gram rep | Eval loss | Identity probes | Private HF commit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base` | 115 | 0.0% `[0.0, 3.2]` | 0/5 | 16.5% | 0/8 | 3/3 | 5/6 | 131.5 | 0.688 | — | — | — |
| `instruction` | 115 | **81.7%** `[73.7, 87.7]` | 0/5 | 3.5% | 0/8 | 2/3 | **2/6** | 13.9 | **0.002** | — | — | — |
| `syllune-1-write` (`v2`) | 21 | 81.0% `[60.0, 92.3]` | 0/5 | 0.0% | 1/8 | 2/3 | 1/3 | 9.6 | 0.000 | **2.3339** | 0/3 | `70180fa` |
| `syllune-exp-v3` (`v3`) | 115 | 63.5% `[54.4, 71.7]` | 1/5 | 1.7% | **4/8** | **0/3** | 3/6 | 26.9 | 0.072 | 2.4620 | **2/3** | `8eda27c` |
| `syllune-exp-v4` (`v4`) | 115 | 68.7% `[59.7, 76.5]` | **2/5** | **0.9%** | **4/8** | **0/3** | **2/6** | 19.7 | 0.040 | 2.4103 | 0/3 | `271911b` |
| `syllune-exp-v4b` (`v4b`) | 115 | 65.2% `[56.1, 73.3]` | 0/5 | 23.5% | 3/8 | **0/3** | 4/6 | 23.1 | 0.074 | — | **3/3** | `2b2e61c` |
| `syllune-exp-v5` (`v5`, **winner**) | 115 | 67.8% `[58.8, 75.7]` | 0/5 | **0.0%** | **4/8** | **0/3** | 3/6 | 21.9 | 0.071 | 2.3950 | **3/3** | `ca47ad2` |
| `syllune-exp-v5b` (`v5b`, NEFTune SFT) | 115 | 62.6% `[53.5, 70.9]` | 1/5 | 5.2% | 3/8 | **0/3** | 3/6 | 19.3 | 0.043 | 2.4046 | **3/3** | `91e13ca` |
| `syllune-exp-v6` (`v6`, Full-FT SFT) | 115 | 53.9% `[44.8, 62.7]` | 0/5 | 1.7% | 3/8 | **0/3** | 4/6 | 28.0 | 0.087 | **2.2410** | **3/3** | `Exp-v6` |
| `syllune-exp-v6b` (`v6b`, Full-FT + LM-DPO) | 115 | 67.8% `[58.8, 75.7]` | 0/5 | 7.8% | **4/8** | 1/3 | 4/6 | 24.4 | 0.056 | 2.4348 | **3/3** | `Exp-v6b` |

## Strict Shared Subset (`21` writing + `8` JFLEG = `29` IDs)

| Model | Format | Harper lint | JFLEG | Science flagged | Missing anchors | Mean words | 3-gram rep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0/21 (0%) | 19.0% | 0/8 | 3/3 | 3/3 | 137.2 | 0.799 |
| `instruction` | **17/21 (81%)** | 4.8% | 0/8 | 2/3 | 1/3 | 15.3 | 0.000 |
| `syllune-1-write` (`v2`) | **17/21 (81%)** | **0.0%** | 1/8 | 2/3 | 1/3 | 9.6 | 0.000 |
| `syllune-exp-v3` (`v3`) | 14/21 (67%) | **0.0%** | **4/8** | **0/3** | 1/3 | 23.2 | 0.067 |
| `syllune-exp-v4` (`v4`) | 16/21 (76%) | **0.0%** | **4/8** | **0/3** | 1/3 | 18.3 | 0.039 |
| `syllune-exp-v4b` (`v4b`) | **18/21 (86%)** | 19.0% | 3/8 | **0/3** | 2/3 | 19.5 | 0.078 |
| `syllune-exp-v5` (`v5`, **winner**) | 17/21 (81%) | **0.0%** | **4/8** | **0/3** | 1/3 | 21.0 | 0.042 |
| `syllune-exp-v5b` (`v5b`, NEFTune SFT) | 17/21 (81%) | **0.0%** | 3/8 | **0/3** | 1/3 | 16.5 | **0.036** |
| `syllune-exp-v6` (`v6`, Full-FT SFT) | 11/21 (52%) | 4.8% | 3/8 | **0/3** | 2/3 | 31.0 | 0.128 |
| `syllune-exp-v6b` (`v6b`, Full-FT + LM-DPO) | 15/21 (71%) | 9.5% | **4/8** | 1/3 | 3/3 | 21.5 | **0.035** |

## Paired McNemar (`format_pass`: tuned vs `instruction`)

- `syllune-1-write` (`v2`): `wins=3, losses=3, n=21, exact p=1.0`
- `syllune-exp-v3` (`v3`): `wins=10, losses=31, n=115, exact p=0.00145`
- `syllune-exp-v4` (`v4`): `wins=10, losses=25, n=115, exact p=0.01667`
- `syllune-exp-v4b` (`v4b`): `wins=9, losses=28, n=115, exact p=0.002563`
- `syllune-exp-v5` (`v5`): `wins=11, losses=27, n=115, exact p=0.01385`
- `syllune-exp-v5b` (`v5b`): `wins=7, losses=29, n=115, exact p=0.0003126`
- `syllune-exp-v6` (`v6`, Full-FT SFT): `wins=6, losses=38, n=115, exact p=9.43e-07`
- `syllune-exp-v6b` (`v6b`, Full-FT + LM-DPO): `wins=9, losses=25, n=115, exact p=0.009041`

## Full-FT DPO Length-Matching Controlled Comparison (`v6` vs `v6b`)

| Run | Length filter | Chosen vs Rej words | SFT Format | DPO Format | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| `v6` (`dpo_r1`) | None | `73.46` vs `50.61` | 53.9% | 12.2% | **-41.7 pts** *(collapse)* |
| `v6` (`dpo_r2`) | None | `51.35` vs `94.97` | 53.9% | 9.6% | **-44.3 pts** *(off-manifold)* |
| **`v6b` (`dpo`)** | `max_length_ratio=1.35` | **`56.18` vs `56.42`** | 47.0% | **67.8%** | **`+20.8 pts`** *(gain!)* |

## `v5b` Length-Matched DPO Ablation (`max_length_ratio=1.35`, `692` mismatched dropped)

| Stage | Format (n=115) | Lint% | Sci flagged | JFLEG | Ctrl | MissA | Words | Rep | ID | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft` (**promoted**) | **62.6%** | 5.2% | **0/3** | 3/8 | 1/5 | 3/6 | 19.3 | 0.043 | **3/3** | **99.31** |
| `dpo` | 59.1% | **3.5%** | 2/3 | **4/8** | **2/5** | **2/6** | 20.9 | **0.037** | **3/3** | 92.40 |

## `v6` Internal Full-FT DPO Collapse Study

| Stage | Format (n=115) | Lint% | Sci flagged | JFLEG | MissA | Words | Rep | ID | Chosen vs Rej words | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `sft` (**promoted**) | **53.9%** | **1.7%** | **0/3** | **3/8** | 4/6 | 28.0 | 0.087 | **3/3** | — | **87.33** |
| `dpo_r1` | 12.2% | 19.1% | 1/3 | 2/8 | **3/6** | 64.5 | **0.045** | **3/3** | `73.46` vs `50.61` | 39.91 |
| `dpo_r2` | 9.6% | 71.3% | 2/3 | 1/8 | 5/6 | 71.3 | 0.529 | 2/3 | `51.35` vs `94.97` | 8.53 |

Earlier `v2` vs `v3` diagnostic chart (with throughput):

![Earlier Syllune v2 vs v3 Comparison](figures/comparison_v2_v3.png)

See [EXPERIMENTS.md](../EXPERIMENTS.md) for full run configurations, failure analyses, and next-step plans.

# Writing v2 screening

Local CPU run on the unmodified instruction checkpoint. Greedy decoding, FP32, four threads, 96 new tokens. The 13 added requests are diagnostic and too few to estimate overall quality.

- The first comment repeated the author's quilt announcement in the first person. The second made a generic observation about tomatoes. Both passed the keyword check. Ask blind readers whether the reply actually engages with the speaker.
- Two of three science edits raised preservation warnings. One removed the sample size of 82. Another changed a possible explanation into an asserted cause. The third retained the interval and qualification.
- Zero of eight JFLEG outputs exactly matched any of four human alternatives after basic normalization. One valid-looking correction fixed the tense of a verb. Others kept subject-verb errors or added explanations. An exact mismatch alone is inconclusive. This is a small custom diagnostic, not the official JFLEG score.

Check the blind sheet for naturalness, grammar and preservation of facts. Offline lint counts include false positives. No fine-tuning result has been measured.

# Original checkpoint screening

Historical v1 results from commit ab30520. Later benchmark versions add texting, tone, comments, research edits and a separate grammar sample. The results below exclude those cases.

Local CPU inference, no training. Both weight files matched their Hub SHA-256 hashes. See configs/pilot.yaml for exact revisions. Python 3.12.13, PyTorch 2.8.0, four threads, FP32, greedy decoding, left-padded batches of 16, 96 new tokens maximum. The base prompt ends with a response cue. The instruction model uses its own chat template. These numbers compare those two setups. Batching, padding and competing CPU work can change timing and outputs.

| Check | Base | Instruction |
| --- | ---: | ---: |
| Format passes on 100 writing prompts | 0 | 84 |
| Format passes on the notebook's ten selected prompts in this run | 0 | 9 |
| Mean words | 80.10 | 13.51 |
| Mean fraction of repeated word trigrams | 61.16% | 0.18% |
| Responses reaching the end token | 0 | 100 |
| Unique responses | 98 | 99 |
| Strict exact-match controls out of five | 0 | 0 |

Base hit the cap on every writing case. A different prompt or stopping rule could improve it. The instruction model passed four of ten ad checks and six of ten hooks checks. These tests measure a subset of observable requirements such as line count and length. They miss whether a post is fresh, true or useful. The math control gave the right number inside extra prose and failed exact match.

For a reflective LinkedIn post about rye selling out by 9 am, Base repeated "I was in the bakery for a while". Instruction returned "Bakery closed early due to demand." Selling out of one loaf type says nothing about closing time. For the Friday sewing machine loan, Instruction wrote "New sewing machine available for Fridays! 🧵✨" and omitted the library. Start with fact preservation in blind review.

This screen reuses ten scenarios across formats. Treat them as ten clusters. The ten-prompt notebook uses sequential generation and reports its own speed. No trained candidate, blind votes or quantized results exist yet.
