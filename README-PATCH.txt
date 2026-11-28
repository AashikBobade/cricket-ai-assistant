Cricket AI V1.3.2 — Query Coverage + Compact Composer Patch

Apply this overlay on top of your current V1.3.1 project.
It replaces only the files listed in OVERLAY-MANIFEST.txt and adds one regression-test file.

WHAT CHANGED

1. Query routing and follow-ups (backend/agents/graph.py)
   - Routes team-count, team-list, and player-team questions to SQL.
   - Resolves "list them all" after a team-count result without asking the LLM to rewrite it.
   - Resolves player pronouns (for example, "which team does he play for?") from the player
     returned by the previous SQL result.
   - Formats common SQL outputs directly (match counts, competitions, team names, team
     appearances, top batter, top bowler and team wins) to reduce latency and answer drift.
   - Tightens cricket-law synthesis: clause 21.12/21.13 is not evidence for Wide judgement or
     Wide counting; cross-reference lists do not prove the detailed text of the referenced rule.

2. SQL templates (backend/services/nl2sql.py)
   - Team counts and team lists use both matches.team1 and matches.team2.
   - Player-team association queries use batting_team and bowling_team appearances and show
     the latest recorded team(s) in the imported match data.
   - Team labels are described as recorded labels, not guaranteed unique franchise identities;
     historical renames may appear separately.

3. Document retrieval (backend/services/retrieval.py)
   - Wide-ball searches target clauses 22.1 (judging), 22.2 (call/signal), 22.3 (revocation),
     and clause 17.3 (validity) where supported by the document.
   - No-ball searches target delivery fairness, infringement, penalty, scoring and validity
     provisions. Clause numbering is deliberately format-aware: for example, the supplied
     ODI/T20 documents use different meanings for clause 21.15.
   - Single-format retrieval can return up to the configured retrieval_top_k (default 8);
     cross-format comparisons remain balanced per format.

4. Frontend (frontend/app.py)
   - Removes the opaque full-width bottom tray around the Streamlit chat composer.
   - Reduces the input height and keeps a compact, bordered composer surface.

5. Version (backend/main.py)
   - API/startup version is bumped to 1.3.2.

SAFE TO APPLY

- No database migration is required.
- No Qdrant collection recreation or document re-ingestion is required.
- Your .env, .venv, data/, logs/, DuckDB files, SQLite metadata, source documents,
  Qdrant vectors and Ollama models are not included or overwritten.

INSTALL

From the project root:

    unzip -o ~/Downloads/cricket-ai-v1.3.2-overlay.zip

Then validate:

    source .venv/bin/activate
    python -m compileall -q backend frontend scripts tests
    pytest -q

Restart FastAPI and Streamlit after applying the patch.

VALIDATION PERFORMED IN THE PATCH-BUILD ENVIRONMENT

- Python compilation: passed.
- Pytest: 20 passed, 18 skipped. The skipped tests require optional runtime dependencies
  (DuckDB, SQLGlot, Qdrant client) that were not installed in the patch-build environment.
- The team-count/list/player-affiliation SQL strings, follow-up routing, and Wide/No-ball
  clause expansions were additionally exercised with isolated function-level checks.
- Full local integration against your DuckDB and Qdrant data remains to be confirmed on your Mac.
