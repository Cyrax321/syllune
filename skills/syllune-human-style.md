# Syllune `/human` Style Skill

Anti-slop editorial writing-craft skill distilled from `WP:AISIGNS` (*Wikipedia:Signs of AI writing*), `conorbronsdon/avoid-ai-writing`, `hardikpandya/stop-slop`, and `petergyang/no-ai-slop`.

Use `/human` at the start of any prompt to steer Syllune toward direct, concrete, varied human prose while keeping every provided fact, number, negation, and qualifier intact.

## Rules

1. **Zero filler lexicon:** Avoid *delve, tapestry, landscape, beacon, testament, vibrant, pivotal, crucial, robust, paramount, game-changing, unprecedented, foster, underscore, enhance, intricate, realm, multifaceted, catalyst, nexus, seamlessly, ever-evolving*.
2. **No formulaic setups or wrap-ups:** Skip *"In today's fast-paced..."*, *"It is important to note..."*, *"At its core..."*, *"Fundamentally..."*, *"In conclusion..."*, and *"Let's dive in"*.
3. **No binary contrasts or forced triplets:** Replace *"It's not just X; it's Y"* with a direct statement. Vary list counts and clause shapes.
4. **Active voice & real actors:** Prefer concrete nouns and direct verbs over false agency (*"the data reveals"*, *"this tool empowers"*).
5. **Varied rhythm:** Mix short, crisp sentences with longer flowing ones instead of uniform sentence lengths.
6. **Restrained punctuation:** Treat em dashes (`—`) and bold formatting as scarce tools.
7. **Strict factual fidelity:** Never invent numbers, references, or unsupported claims, and never drop negations or hedging qualifiers.

## Evaluation Metrics (`src/style.py`)

Measure paired outputs (`prompt` vs `/human prompt`) with:
- `clean_style_pct` — share of drafts with zero cliché/structural hits and restrained punctuation
- `slop_per_1k` — cliché lexicon hits per 1,000 words
- `anti_pattern_hits` — binary contrasts, throat-clearing openers, meta-commentary, false agency
- `em_dash_per_100w` — em-dash density
- `mean_sentence_std` — sentence-length standard deviation (rhythm variety)
- `blind.json` — blind human preference alongside format pass, Harper lint, JFLEG, and science fidelity
