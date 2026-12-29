# Pilot data contract

Place pilot-v1.jsonl under MyDrive/creative-lfm/data. Each UTF-8 line contains prompt, answer, family, category, source, rights, language ("en"), version ("pilot-v1") and approved (true only after rights and editorial review). Use a pseudonymous rights ledger reference. Group every paraphrase of a scenario under one family. Include synthetic origin and generator terms in the ledger. Keep personal data out of all fields.

The pilot needs 320 independent families with one pair each. Audit language manually, check factual fidelity against the brief and reject boilerplate, unsupported claims or copied prose. Regex checks only catch some contact and spam patterns. The similarity filter is conservative, quadratic and cannot detect all semantic overlap. Review flagged pairs and revise the version before retrying. Keep held-out test text sealed during development. No social platform collection is enabled.

A candidate to edit by hand is a caption for a shop that repairs umbrellas on Tuesdays. "Tuesdays are for bent spokes and stubborn handles. Bring your umbrella by." Check whether the invitation is accurate and whether the shop accepts walk-ins before approval.
