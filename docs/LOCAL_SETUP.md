# Local setup and service commands

The [root README](../README.md) contains the complete project documentation. This page is a quick local reference for starting the current Cricket AI checkout.

## First setup

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure the Ollama chat and embedding model names in `.env`, start Ollama, and start Docker Desktop. Qdrant is defined in `docker-compose.yml`:

```bash
docker compose up -d
```

## Start the API and UI

Run both commands from the project root in separate terminal tabs:

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The repository root is required as the working directory so Streamlit's Python process can import the `frontend` package.

## Health and logs

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8501/_stcore/health
docker compose ps
ollama list
ollama ps
tail -f logs/cricket-ai.log
```

Trace the latest or a specific request:

```bash
python scripts/show_request_trace.py --latest
python scripts/show_request_trace.py <request-id>
```

## Stop services

Stop Streamlit and Uvicorn with Ctrl+C in their terminal tabs. Stop Qdrant with:

```bash
docker compose stop
```

This does not remove local data. `docker compose down -v` would remove the mounted Qdrant data and should only be used when that data is intentionally being deleted.
