# Cricket AI — Offline and Local Evaluation

The benchmark separates query understanding, SQL execution and document retrieval. A passing
planner score does **not** imply that generated answers are factually correct; each stage has a
separate report and must be reviewed.

## Stage 1 — 250-case query planning benchmark

The benchmark contains:

| Category | Cases | Checks |
|---|---:|---|
| SQL analytics | 100 | Route, operation, metric, player/team entity, competition, rank and limit |
| Rules/document questions | 70 | Correct RAG route, format and retrieval intent |
| Terminology | 20 | Glossary / scorecard terminology classification |
| Follow-up conversations | 40 | Context inheritance and explicit slot changes |
| Ambiguity | 20 | Clarification instead of silently guessing |

Run:

```bash
python evaluation/generate_benchmark.py
python evaluation/runner.py --fail-below 0.95
```

This stage uses no Ollama, DuckDB or Qdrant calls. It evaluates structured plan fields and writes
`evaluation/reports/latest_plan_eval.json` and `.md`.

## Stage 2 — SQL compiler and execution fixture

Run:

```bash
python evaluation/run_sql_fixture.py
```

This creates an in-memory synthetic DuckDB fixture. It compiles all 100 SQL benchmark cases,
executes them, then checks golden outcomes for player runs, distinct player appearances, both-side
team names, competition isolation, team wins, second rank, bowler wickets and economy rate.
It does not read or mutate the real `data/cricket/cricket_catalog.duckdb`.

## Stage 3 — RAG retrieval integration

Start Docker/Qdrant and Ollama, ensure the ODI/T20 documents (or other rulebooks being evaluated)
are indexed, then run:

```bash
python evaluation/run_rag_eval.py --top-k 8
```

For a quick sample:

```bash
python evaluation/run_rag_eval.py --limit 10 --top-k 8
```

This stage performs live embeddings and hybrid retrieval against the current local corpus. It checks
whether a relevant section/topic appears in the top-k passages and whether format-scoped retrieval
leaks passages from another format. Cases with no eligible indexed document are reported as
**uncovered**, not incorrectly counted as retrieval failures. It writes
`evaluation/reports/latest_rag_eval.json`.

## Stage 4 — Answer evaluation

Run a targeted set of benchmark questions in both Quick and Deep modes after Stages 1–3. Compare:

- The generated structured query plan with the user's intent.
- Executed SQL with the plan's metric, entity, ranking and filters.
- SQL rows with the final answer's numeric claims.
- Retrieved source sections with every material rule claim and citation.
- Follow-up context before and after explicit metric/competition/format changes.

The plan benchmark and SQL fixture do not claim end-to-end answer accuracy. The RAG runner measures
retrieval only; it does not grade the local model's prose or whether every generated claim is
entailed by a citation. That last stage remains a distinct model-answer evaluation.

## Release interpretation

- **Planning accuracy:** expected structured slots matched exactly.
- **SQL fixture:** all supported plans compile/execute, and selected golden results match.
- **RAG recall:** expected topic/section appears in top-k passages for the indexed corpus.
- **Format isolation:** requested-format queries return only that format or global documents.
- **Answer accuracy:** final claims match executed SQL rows or cited document text.

A release is not approved merely because `pytest` passes. Review all stage reports and ensure no
competition/format leakage, unsupported statistic or fabricated citation remains.
