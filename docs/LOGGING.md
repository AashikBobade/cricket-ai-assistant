# Cricket AI unified logs

Cricket AI writes application, planner, SQL, RAG, LLM and API events to one structured JSON Lines file:

```text
logs/cricket-ai.log
```

The file rotates at 10 MB and keeps five backups (`cricket-ai.log.1`, etc.). Rotation is retention, not separate subsystem logging. Console output remains human-readable.

## Follow the live log

```bash
tail -f logs/cricket-ai.log
```

## Find a single request

Every `/chat` request receives a `request_id`. Copy it from the API response or the `CHAT_ENDPOINT_RECEIVED` record, then run:

```bash
python scripts/show_request_trace.py <request_id>
```

To show the most recent request trace:

```bash
python scripts/show_request_trace.py --latest
```

Each JSON record can include `request_id`, `conversation_id`, `mode`, `route`, `operation`, `competition`, `dataset_scope`, stage timings, executed SQL preview, retrieved section references, answer preview and validation status. Search the file with `grep` or `jq` as needed:

```bash
grep '"request_id":"YOUR_REQUEST_ID"' logs/cricket-ai.log
```

Old subsystem log files are not deleted by this patch. New application events are routed to `cricket-ai.log` so you can compare old logs during migration without losing historical evidence.
