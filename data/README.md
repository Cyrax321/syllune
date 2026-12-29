# Writing corpus v1

Private noncommercial research only. Keep these credits with the run. No raw examples or personal identifiers from source metadata belong in Git. The manifest stores source row references, categories and family IDs. The code pins Hub commits and SHA-256 hashes and normalizes whitespace and Unicode. The default run excludes the synthetic smoke set.

| Source and attribution | Selected | Processing |
| --- | ---: | --- |
| [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots), Nazneen Rajani, Lewis Tunstall, Edward Beeching, Nathan Lambert, Alexander M. Rush and Thomas Wolf, Hugging Face (2023), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 301 | Single-turn human demonstrations from train only. Keep the original request and answer. |
| [OpenAssistant Conversations](https://huggingface.co/datasets/OpenAssistant/oasst1), OpenAssistant contributors (2023), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | 7 | English root requests with reviewed top-ranked responses. Reject deleted, synthetic or flagged messages. |
| [NeuML LinkedIn posts](https://huggingface.co/datasets/NeuML/neuml-linkedin-202501), NeuML (2025), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | 12 | Actual company post openings before links paired with newly written briefs. Exclude account details and engagement metrics. Group the entire company together. |

The English pilot contains 58 X requests, 41 other social posts, 17 Instagram or caption tasks, 13 LinkedIn examples, 43 texts and notes, 26 rewrites, 25 copywriting requests, 58 stories or dialogue tasks, 35 poetry prompts and four video-related requests. Categories are broad editorial labels. Texts are writing demonstrations, not harvested private chats. One company dominates LinkedIn. Collect more personal storytelling, video titles, threads and hooks before making broad claims.

Selection used task terms, source review signals where available, prompt inspection, sample answer checks, template length, spam and contact filters, and removal of off-topic matches and boilerplate. The selected IDs freeze editorial choices. The approved field means included for this private experiment only. Rights and sensitive content were not independently verified line by line. Review before any wider use. No permission for publication or commercial deployment is implied.

With seed 42, the 309 groups yield 260 train, 30 validation and 30 test examples. Similarity checks are lexical. Paraphrases may evade them. All 320 fit 256 tokens using the pinned chat template. Run `python -m tests.hub` to reproduce this check without training.

## Optional custom Drive corpus

Place pilot-v1.jsonl under MyDrive/creative-lfm/data. Each UTF-8 line contains prompt, answer, family, category, source, rights, language ("en"), version ("pilot-v1") and approved (true only after rights and editorial review). Use a pseudonymous rights ledger reference. Group every paraphrase of a scenario under one family. Include synthetic origin and generator terms in the ledger. Keep personal data out of all fields.

The pilot needs 320 independent families with one pair each. Audit language manually, check factual fidelity against the brief and reject boilerplate, unsupported claims or copied prose. Regex checks only catch some contact and spam patterns. The similarity filter is conservative, quadratic and cannot detect all semantic overlap. Review flagged pairs and revise the version before retrying. Keep held-out test text sealed during development. No social platform collection is enabled.

A candidate to edit by hand is a caption for a shop that repairs umbrellas on Tuesdays. "Tuesdays are for bent spokes and stubborn handles. Bring your umbrella by." Check whether the invitation is accurate and whether the shop accepts walk-ins before approval.
