# Vocabulary schema inventory

`src/penrose/vocabulary.json` is the machine-readable source of truth for shared documentation
metadata: research verdicts, routing states, gate titles, ordered pipeline stages, dashboard glossary
entries, audience labels, and canonical document links.

Previously, the dashboard glossary and pipeline arrays were maintained directly in
`dashboard/index.html`; verdict and routing summaries were repeated in `README.md`, `docs/GATES.md`,
`docs/OPERATING.md`, and `documentation/`; and the website builder had no shared vocabulary data.
Those Markdown files remain the source of deeper narrative and operating guidance. Their repeated
mentions are prose, not independent machine-readable registries.

Run `python scripts/generate_vocabulary.py` after changing the schema. It updates the marked block in
`dashboard/index.html` and `documentation/_generated/vocabulary.json`. The public website builder
copies the latter to `docs/vocabulary.json`. `python scripts/generate_vocabulary.py --check` and the
test suite reject stale output.

