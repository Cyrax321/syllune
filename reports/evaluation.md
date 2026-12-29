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
