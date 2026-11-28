# Model quantization experiments on Apple Silicon

## Important distinction

Ollama model tags downloaded from its library are already packaged model variants. For example, `qwen3.5:4b` is a ready-to-run model artifact. Changing `OLLAMA_MODEL` in `.env` selects another model; it does not quantize weights itself.

For GGUF experiments, download a compatible GGUF model file from a source you trust, then import it into Ollama. Ollama does **not** quantize a GGUF file during import; quantize it before import with llama.cpp tools. Ollama also has a create-time quantization option for supported Safetensors imports; the available quantization modes depend on the installed Ollama version and model architecture. Check the current import documentation before using it. See the current Ollama import documentation:
https://github.com/ollama/ollama/blob/main/docs/import.md

## A. Compare existing quantized variants (easiest)

1. Find a Qwen 3.5 4B GGUF repository with clearly documented model provenance and quantization, such as Q4_K_M, Q5_K_M or Q8_0.
2. Download one compatible single-file GGUF into `models/` (not into Git).
3. Create `models/Modelfile.q4`:

   ```text
   FROM ./qwen3.5-4b-Q4_K_M.gguf
   PARAMETER num_ctx 8192
   PARAMETER temperature 0.1
   ```

4. Import it:

   ```bash
   cd models
   ollama create qwen35-4b-q4km -f Modelfile.q4
   ollama run qwen35-4b-q4km
   ```

5. Change `.env` to `OLLAMA_MODEL=qwen35-4b-q4km`, restart FastAPI and run the same evaluation questions.

## B. Quantize your own FP16 GGUF with llama.cpp

This requires enough disk for the original weights, converted F16 GGUF, and quantized output. A 4B F16 checkpoint can still consume several GB of RAM/disk during conversion. On a 16 GB Mac, do not run this alongside all chatbot services.

```bash
brew install cmake
 git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j 4 --target llama-quantize
```

The Hugging Face-to-GGUF conversion step depends on the exact model architecture and llama.cpp version. Use the converter instructions in the llama.cpp repository, verify the architecture is supported, then quantize:

```bash
./build/bin/llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

Import the resulting GGUF into Ollama using section A. Do not assume every new multimodal architecture is supported by every converter/build version.

## C. Benchmark consistently

For each model/quantization, record:
- model tag and exact quantization
- model file size
- peak memory pressure / swap
- time to first token and total answer time
- SQL execution accuracy on a fixed test set
- JSON/tool-routing success rate
- RAG groundedness and citation accuracy

Keep `LLM_NUM_CTX=8192` fixed while comparing quantizations. Larger context windows increase memory use and make comparisons less fair.
