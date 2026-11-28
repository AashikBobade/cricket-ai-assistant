"""Import user-provided tabular files into uniquely named DuckDB tables."""

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from backend import db
from backend.config import settings


def _safe_name(value: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(value).stem).strip("_").lower()
    if not name or name[0].isdigit():
        name = f"table_{name}"
    return name[:40]


def _json_safe(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _frames(path: Path) -> dict[str, pd.DataFrame]:
    ext = path.suffix.lower()
    if ext == ".csv":
        return {"data": pd.read_csv(path)}
    if ext == ".tsv":
        return {"data": pd.read_csv(path, sep="\t")}
    if ext == ".parquet":
        return {"data": pd.read_parquet(path)}
    if ext in {".jsonl", ".ndjson"}:
        return {"data": pd.read_json(path, lines=True)}
    if ext == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            obj = obj.get("data", [obj])
        if not isinstance(obj, list):
            obj = [obj]
        return {"data": pd.json_normalize(obj, sep="_")}
    if ext in {".xlsx", ".xlsm"}:
        return pd.read_excel(path, sheet_name=None, engine="openpyxl")
    raise ValueError(f"Unsupported tabular file type: {ext}")


def ingest_tabular(path: Path, filename: str, document_id: str) -> list[dict[str, Any]]:
    frames = _frames(path)
    suffix = document_id.replace("-", "")[:8]
    results: list[dict[str, Any]] = []
    con = duckdb.connect(
        str(settings.cricket_db),
        config={"enable_external_access": "false", "memory_limit": settings.duckdb_memory_limit},
    )
    try:
        for sheet_name, frame in frames.items():
            if frame.empty:
                continue
            table_name = f"upload_{suffix}_{_safe_name(sheet_name)}"
            con.register("_upload_frame", frame)
            con.execute(f'CREATE TABLE "{table_name}" AS SELECT * FROM _upload_frame')
            con.unregister("_upload_frame")
            description = con.execute(f'DESCRIBE "{table_name}"').fetchall()
            row_count = int(con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0])
            sample = con.execute(f'SELECT * FROM "{table_name}" LIMIT 3').fetchdf().to_dict(orient="records")
            schema = {
                "table_name": table_name,
                "description": f"Imported from {filename} [{sheet_name}]",
                "columns": [{"name": row[0], "type": row[1]} for row in description],
                "sample_rows": [
                    {key: _json_safe(value) for key, value in item.items()}
                    for item in sample
                ],
            }
            db.register_table("cricket", table_name, filename, row_count, schema, document_id=document_id)
            results.append({"table_name": table_name, "row_count": row_count, "schema": schema})
    finally:
        con.close()
    return results


def delete_document_tables(document_id: str) -> list[str]:
    """Drop DuckDB tables created from one uploaded tabular document."""
    records = db.list_tables_for_document(document_id)
    table_names = [item["table_name"] for item in records]
    if table_names and settings.cricket_db.exists():
        con = duckdb.connect(
            str(settings.cricket_db),
            config={"enable_external_access": "false", "memory_limit": settings.duckdb_memory_limit},
        )
        try:
            existing = {row[0].lower() for row in con.execute("SHOW TABLES").fetchall()}
            for name in table_names:
                if name.lower() in existing:
                    safe_name = name.replace('"', '""')
                    con.execute(f'DROP TABLE IF EXISTS "{safe_name}"')
        finally:
            con.close()
    db.delete_table_records_for_document(document_id)
    return table_names
