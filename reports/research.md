# Can 230M parameters write a useful post?

## M0 decision

Proceed with a private, English short-form trial. Start with a job we can check by hand. Give the model a few facts and ask for a caption that sounds like a person and keeps those facts intact. A polished invented detail counts as a failure. [Liquid's model card](https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/README.md) explicitly discourages creative writing. Long plots, novel metaphors, complex briefs and consistent voice across a thread are high-risk tests. Keep the original if adaptation loses.

## Which model?

[Base](https://huggingface.co/LiquidAI/LFM2.5-230M-Base) predicts continuations. Give it a plain brief and a response cue. The [requested checkpoint](https://huggingface.co/LiquidAI/LFM2.5-230M) is already post-trained. Use its native chat template and start the adapter there to preserve its instruction skills. Compare both as users would operate them. Different templates confound a pure weights comparison. Compare adapter and parent with identical formatting.

Both Hub snapshots list 229,693,184 BF16 parameters. The [configuration](https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/config.json) describes a causal decoder of width 1,024. Eight double-gated short convolutions (cache length 3) handle local patterns. Six grouped-query attention layers at zero-based indices 2, 4, 6, 8, 10 and 12 share eight KV heads across 16 query heads. It uses rotary positions, RMS normalization, SwiGLU with inner width 2,560 and tied embeddings. BPE has 65,536 entries including special tokens. Padding is 0, BOS 1 and chat end 7. Use each snapshot's own end settings. Config allows 128,000 positions but the card advertises 32,768. Stay within 512 for the pilot.

The [Liquid AI model license v1.0](https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/LICENSE) has redistribution conditions including license, change and notice requirements. Section 5 limits commercial use with a $10M annual revenue threshold. Review eligibility before commercial deployment, including exactly at the boundary. Approval covers private research only. Review both licenses and derivative status before any adapter or merged release.

## How to change the model

[Transformers](https://huggingface.co/docs/transformers/model_doc/lfm2) supports the parent architecture natively. Keep remote code off. [Liquid documents TRL SFT](https://docs.liquid.ai/lfm/fine-tuning/trl). Start with Transformers Trainer and [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) for direct control of labels. TRL is an alternative after validating template masking. An assistant-only loss must skip the brief. Otherwise copying prompts can reduce loss while answers stay poor.

Freeze the parent. Learn two small matrices per query and value projection, rank 8 and alpha 16, dropout 0.05. That changes 172,032 trainable parameters across 12 projections. This deliberately leaves convolutions alone. Try MLP targets if it underfits. Four-bit QLoRA reduces frozen weight storage but adds quantization error and kernel dependencies for little absolute saving here. Full tuning risks forgetting. Revisit continued pretraining only for a demonstrated domain gap with cleared text. Preference tuning needs reliable paired judgments first.

Pilot on 256 reviewed training examples plus 32 validation and 32 test, one epoch, AdamW, 1e-4, effective batch 16, linear decay, one warmup step. Evaluate and save every four optimizer updates. Stop after two stale evaluations. Compare 5e-5 on the same split before varying rank, length or a second epoch. Test resume on a disposable pilot run. Never select by training loss.

## Corpus plan

[Source registry](../data/manifests/sources.csv) records candidates and exclusions. The original plan predates the [private writing pilot](../data/README.md). Its current settings and source decisions supersede the planning estimates here. Quora terms could not be verified. Require explicit collection, training and redistribution rights. Reddit requires separate permission for model training. Neither a public URL nor a dataset upload establishes rights. Keep source records and opt-outs. Prefer commissioned originals with written rights. Keep synthetic drafts separate until reviewed for factual fidelity, clichés, copied text and personal information.

Grow to 2,000 reviewed pairs only after the pilot. Aim for 25% rewrites, tone and rough notes, 20% X and hooks, 15% LinkedIn and personal branding, 10% Instagram, 10% YouTube, 10% marketing and 10% short fiction and dialogue. Cross-tag 15% for variations. Split 80/10/10 by underlying brief and source family after clustering near duplicates. Quarantine benchmark overlaps before splitting. Reserve private test cases for final selection.

## Colab budget

[Colab capacity varies](https://research.google.com/colaboratory/faq.html). Budget 8 GiB free VRAM for 256 tokens at microbatch one, prefer 12–16 GiB for 512 at two to four, and 8 GiB host RAM. These are planning estimates. Both weight files together occupy about 0.92 GB. Allow 6 GiB scratch and 2 GiB Drive for caches, states and logs, plus 1–2 GiB per merged export. Measure free memory, peak allocation and disk before scaling. Use BF16 where supported, otherwise FP16 autocast with FP32 weights. Reduce microbatch and increase accumulation after OOM. Changing length requires a new run.

256 × 512 gives at most 131,072 input positions. At a hypothetical 500–2,000 training tokens/s that takes 1–4.4 minutes plus startup, evaluation and saving. At 10 generated tokens/s, 100 × 96 tokens take up to 16 minutes per sequential pass excluding prefill. Measure actual throughput on the allocated machine. No paid runtime authorized.

## Evidence and delivery

Freeze 100 briefs across formats, plus regression controls. Record latency, truncation, exact constraint passes, distinct n-grams, repeated trigrams and length. Audit copied spans against training text. Blind two readers to model identity, randomize order, allow ties and score naturalness, originality, creativity, grammar, readability, relevance, tone and instruction adherence from 1–5. Report wins and ties by task with uncertainty clustered by brief. Require a preference advantage over the parent without factual or control regression. If inconclusive, retain the parent. Keep development and final evaluations separate.

M0 verifies sources and compatibility. M1 puts code, tests, YAML, reports and notebooks in private GitHub. M2 obtains and audits examples. M3 runs the notebook from a selected Git revision, checks hardware, installs pins, reads Colab Secrets, mounts Drive and verifies a persisted inference record. M4 benchmarks both parents before training. M5 runs the gated pilot with resumable Trainer states. M6 compares one change at a time on validation. M7 locks the candidate and opens held-out cases for blind review and regression checks. M8 packages adapters, optional merged weights, cards, examples and provenance after review. Hub publishing requires separate approval. Git contains no weights, credentials or private examples.
