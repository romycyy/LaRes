# Research data

Where the numbers live. `RESEARCH_HANDOFF.md` at the root holds ideas and process only (split on 2026-12-01).

| File or directory | What it holds | Written by |
|---|---|---|
| `decision_blocks.md` | One block per decision, D-001 onward: direction, hypothesis, prediction, protocol command and git SHA, the recorded `metrics` and `controls`, the decision summary, the next step | `python scripts/research.py decide --handoff` (appends); D-001 to D-095 moved verbatim from the old handoff |
| `v4_retry_audit.md` | Direction V4's T0: which earlier conclusions depended on the old teacher or task, what each supports, and the smallest new test on the Eureka benchmark | By hand, 2026-12-02 |
| `evidence_pre_ledger.md` | The evidence log from before the ledger (2026-08 to 2026-10-13): MetaWorld push phases 0-7, the debug cycle, Stage E and Stage F, with every table | Frozen; moved verbatim from the old handoff |
| `../../research/ideas/R-*.json`, `../../research/decisions.jsonl` | The structured ledger: each idea's protocol, triage rounds, result, both verdicts, decision | `scripts/research.py` |
| `../../research/STATE.md` | Generated one-page loop state | `research.py state` (and every mutating command) |
| `../SESSION_*_SUMMARY.md` | One summary per working session: results tables, costs, caveats | By hand at the end of a session |
| `../../logs/pen_spin/<study>/` | Committed per-study summaries (`summary.json`, `research_result.json`, `frozen_config.json`); per-case cells and traces stay on the GPU box | The study modules |
| `../../config/pen_spin/`, `../../config/manifests/` | Frozen controller assets; evaluation manifests | The study modules |

**Older references.** Documents written before 2026-12-01 (session summaries, direction files, `research/constraints.json`
before its sources were repointed, `docs/deprecated/`) cite sections of `RESEARCH_HANDOFF.md`. A section such as
"Phase 5", "The incumbent does not reproduce" or "The repair ablation (AC-6, E6, E9)" is now in
`evidence_pre_ledger.md`; a decision heading such as "... (D-0NN, date)" is now in `decision_blocks.md`. The research
briefing still reads the handoff's "Where this stands" and "Questions requiring a research decision" sections, which
are now current rather than the 2026-10-13 text.
