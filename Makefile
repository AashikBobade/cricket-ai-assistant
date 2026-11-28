SHELL := /bin/bash
.PHONY: api ui test qdrant-up qdrant-down check

qdrant-up:
	docker compose up -d
qdrant-down:
	docker compose down
api:
	uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
ui:
	streamlit run frontend/app.py --server.port 8501
check:
	python scripts/check_env.py
test:
	pytest -q
