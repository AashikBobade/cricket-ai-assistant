# Universal AI Assistant — Quick Start & Monitoring

Daily commands for starting, checking, monitoring and stopping the local chatbot on your Mac.

**Project folder:** `~/Downloads/universal-ai-assistant`  
**Chat model:** `qwen3.5:4b`  
**Embedding model:** `nomic-embed-text:v1.5`

---

## 1. Start the chatbot

Run these in order.

### 1. Start Docker Desktop

```bash
open -a Docker
```

Wait until Docker Desktop has finished starting and the Docker Engine is running.

### 2. Start Ollama

```bash
open -a Ollama
```

### 3. Start Qdrant

```bash
cd ~/Downloads/universal-ai-assistant && docker compose up -d
```

### 4. Start the backend

Open a **new Terminal window/tab**:

```bash
cd ~/Downloads/universal-ai-assistant && source .venv/bin/activate && uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Keep this terminal open.

### 5. Start the frontend

Open **another new Terminal window/tab**:

```bash
cd ~/Downloads/universal-ai-assistant && source .venv/bin/activate && streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Keep this terminal open.

**Open the chatbot:** http://localhost:8501

---

## 2. Quick health checks

Run from any Terminal window:

```bash
# Docker containers (Qdrant should be listed)
docker ps

# Ollama models installed on disk
ollama list

# Ollama API (should return the installed model list)
curl http://localhost:11434/api/tags

# Backend health
curl http://localhost:8000/health

# Frontend health
curl http://localhost:8501/_stcore/health

# Qdrant response
curl http://localhost:6333
```

---

## 3. Monitor resource usage

### A. Docker / Qdrant CPU and memory

Show live resource usage for every running container:

```bash
docker stats
```

This displays CPU %, memory usage/limit, network I/O, disk I/O and process count. Press **Ctrl + C** to stop the stats display; this does **not** stop the containers.

Take a one-time snapshot instead:

```bash
docker stats --no-stream
```

See Docker's disk usage:

```bash
docker system df
```

Check Qdrant container status:

```bash
docker compose ps
```

### B. Ollama model status and GPU placement

```bash
ollama ps
```

This shows models currently loaded, their size, context and processor placement. The `PROCESSOR` column is especially useful:

- `100% GPU` — model placed on the GPU.
- `100% CPU` — model placed in system memory / CPU execution.
- A CPU/GPU split — model is split between the two.

An empty list is normal when no model is currently loaded. Ollama loads models when the application sends an inference request.

Check downloaded models:

```bash
ollama list
```

**Important:** `ollama ps` reports model placement, not a live GPU-utilization percentage.

### C. Mac CPU usage — live

```bash
top -o cpu
```

This opens a live process monitor sorted by CPU use. Press **q** to exit.

For a one-time list of the busiest processes:

```bash
ps -Ao pid,comm,%cpu,%mem,rss | sort -nrk3 | head -15
```

### D. Mac memory usage

Check current memory pressure:

```bash
memory_pressure
```

Show virtual-memory statistics:

```bash
vm_stat
```

For a live process list sorted by memory use:

```bash
top -o mem
```

Press **q** to exit.

### E. Apple Silicon GPU / CPU power and activity

On the M2 Mac, use macOS's built-in `powermetrics` sampler:

```bash
sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -n 5
```

Enter your Mac login password when prompted. It collects five samples, one second apart. Look for CPU and GPU frequency/power information and **GPU HW active residency**. This is a useful indication of GPU activity; it is not the same as a persistent GPU monitor.

To check which samplers your macOS version exposes:

```bash
powermetrics -h
```

If the combined command reports an unavailable sampler, use the supported sampler names shown by that help output. To inspect only GPU activity:

```bash
sudo powermetrics --samplers gpu_power -i 1000 -n 5
```

### F. Monitor Ollama and Qdrant together

A practical monitoring routine while asking questions in the chatbot:

**Terminal window 1 — Ollama model placement**
```bash
watch -n 2 ollama ps
```

macOS does not include `watch` by default. Use this portable alternative instead:

```bash
while true; do clear; date; ollama ps; sleep 2; done
```

Press **Ctrl + C** to exit the loop.

**Terminal window 2 — Docker container usage**
```bash
docker stats
```

**Terminal window 3 — Mac CPU**
```bash
top -o cpu
```

---

## 4. Stop the chatbot

1. Press **Ctrl + C** in the frontend terminal.
2. Press **Ctrl + C** in the backend terminal.
3. Stop Qdrant from any terminal:

```bash
cd ~/Downloads/universal-ai-assistant && docker compose stop
```

Docker Desktop and Ollama can remain open in the background. You do not need to stop them every day.

To unload a model and release its model memory before ending the session, see which models are loaded:

```bash
ollama ps
```

Then stop the model by its exact name, for example:

```bash
ollama stop qwen3.5:4b
```

Only do this when you want to unload it. It does not delete the downloaded model.

---

## 5. Notes for this Mac

- This is an **Apple Silicon M2** Mac. Ollama supports Apple GPU acceleration through Metal when run natively as the Ollama macOS application.
- Apple Silicon uses **unified memory** shared by the CPU and GPU; do not interpret it as separate PC-style GPU VRAM.
- `docker stats` monitors the Qdrant container. It does not show native Ollama GPU usage.
- `nvidia-smi` is not the right GPU-monitoring command for this Mac.
- The `powermetrics` command may ask for administrator permission.
- `ollama list` shows models downloaded on disk; `ollama ps` shows models currently loaded.
- Keep `.env`, `.venv/` and `data/` intact during normal use.

> **Data safety:** Do not use `docker compose down -v` or delete the project's `data/` folder for routine shutdown. Your local Qdrant data should be retained.
