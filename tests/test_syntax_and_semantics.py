import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_backend_and_frontend_python_files_parse():
    files = list((ROOT / "backend").rglob("*.py"))
    files.extend((ROOT / "frontend").rglob("*.py"))
    assert files
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_critical_newline_joins_are_valid_source():
    graph = (ROOT / "backend/agents/graph.py").read_text(encoding="utf-8")
    nl2sql = (ROOT / "backend/services/nl2sql.py").read_text(encoding="utf-8")
    assert '"\\n".join' in graph
    assert '"\\n".join' in nl2sql
    assert 'SQL_GENERATED\\nSQL:' in nl2sql
