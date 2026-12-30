# Universal Anti-Slop Human-Style Dataset (`data/human_style/`)

Model-agnostic, MIT-licensed editorial rewrite dataset & style lexicon extracted from the top open-source anti-AI-slop writing-craft repositories. Designed to be reused across **any** model (`Syllune-1`, `Syllune-2`, Qwen, Llama, Gemma, Mistral, etc.) for `/human` control-token SFT, DPO preference alignment, and prose auditing.

## Files

- **`style_pairs.jsonl`** — **55** curated human editorial pairs (`48` Before/After rewrites + `7` `preserve` non-over-edit checks), each containing `prompt` (with `/human ` prefix), `chosen` / `answer`, `rejected`, `pattern`, `kind`, `fact_safe`, `source`, `revision`, and `license`.
  - Use `style.load_style_pairs(strict_facts=True)` to filter to strictly `fact_safe` pairs (excludes 3 examples where `chosen` adds numbers absent from `rejected` — e.g. illustrative stats or derived arithmetic).
- **`anti_slop_rules.json`** — unified lexicon (`47` banned filler words, throat-clearing openers, emphasis crutches, meta-commentary, vague declaratives, jargon replacements, empty phrases, and all `56` numbered pattern categories from `avoid-ai-writing`).

## Provenance & MIT Attribution

| Repository | Pinned Commit | Stars (snapshot) | License | Copyright Notice |
| --- | --- | ---: | --- | --- |
| [`blader/humanizer`](https://github.com/blader/humanizer) | `897c4c2` | 85,814 | MIT | Copyright (c) 2025 Siqi Chen |
| [`hardikpandya/stop-slop`](https://github.com/hardikpandya/stop-slop) | `8da1f03` | 19,890 | MIT | Copyright (c) 2025 Hardik Pandya |
| [`petergyang/no-ai-slop`](https://github.com/petergyang/no-ai-slop) | `000650b` | 14,474 | MIT | Copyright (c) 2026 Peter Yang |
| [`conorbronsdon/avoid-ai-writing`](https://github.com/conorbronsdon/avoid-ai-writing) | `96380cb` | 7,110 | MIT | Copyright (c) 2026 Conor Bronsdon |

### Excluded
- **`jalaalrd/anti-ai-slop-writing`** (692 stars) — **excluded** because no open-source license (`SPDX: NONE`) is attached to the repository.

## Rebuild

```bash
python scripts/build_human_style_dataset.py <dir_with_repo_checkouts_and_shas.json>
```
