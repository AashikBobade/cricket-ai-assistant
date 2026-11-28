import pytest
from backend.services.nl2sql import validate_sql

def test_rejects_non_select(monkeypatch):
    monkeypatch.setattr("backend.services.nl2sql.schema_context", lambda workspace_id: ("", {"matches"}))
    with pytest.raises(ValueError):
        validate_sql("DROP TABLE matches", "cricket")

def test_rejects_unknown_table(monkeypatch):
    monkeypatch.setattr("backend.services.nl2sql.schema_context", lambda workspace_id: ("", {"matches"}))
    with pytest.raises(ValueError):
        validate_sql("SELECT * FROM secrets", "cricket")

def test_accepts_registered_select(monkeypatch):
    monkeypatch.setattr("backend.services.nl2sql.schema_context", lambda workspace_id: ("", {"matches"}))
    sql = validate_sql("SELECT COUNT(*) AS n FROM matches", "cricket")
    assert "SELECT" in sql.upper()
