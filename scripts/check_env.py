import importlib.util
import platform
import shutil
import sys

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform(), platform.machine())
for binary in ("ollama", "docker"):
    print(f"{binary}:", shutil.which(binary) or "NOT FOUND")
for package in ("fastapi", "streamlit", "qdrant_client", "duckdb", "sqlglot", "langgraph", "docling"):
    print(f"{package}:", "installed" if importlib.util.find_spec(package) else "not installed")
