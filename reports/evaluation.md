# Original checkpoint screening

Historical v1 results from commit ab30520. The current benchmark adds two writing requests for texting and tone. The results below exclude both new cases.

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
