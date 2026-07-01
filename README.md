# Qwen2.5-VL with vLLM

This repo contains a small launcher that downloads `Qwen/Qwen2.5-VL-7B-Instruct` and serves it through vLLM's OpenAI-compatible API.

## Files

- `serve_qwen25_vl_vllm.py`: downloads the model and starts `vllm serve`
- `Dockerfile`: GPU container for download + serving

## Requirements

- NVIDIA GPU with enough VRAM for `Qwen2.5-VL-7B-Instruct`
- NVIDIA Container Toolkit installed so Docker can access the GPU
- Hugging Face token in `HF_TOKEN`

## Build

```bash
docker build -t qwen25-vl-vllm .
```

## Run

This mounts a persistent model directory so the model does not need to be downloaded again on every start.

```bash
mkdir -p models

docker run --rm \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$(pwd)/models:/models" \
  qwen25-vl-vllm
```

The container starts the OpenAI-compatible server on `http://localhost:8000/v1`.

The served model name is `qwen2.5-vl-7b` and the default API key is `local-qwen`.

## OpenAI-style request

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-qwen" \
  -d '{
    "model": "qwen2.5-vl-7b",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Describe this image in one sentence."
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg"
            }
          }
        ]
      }
    ]
  }'
```

## Useful overrides

Change the API key:

```bash
docker run --rm \
  --gpus all \
  --ipc=host \
  -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$(pwd)/models:/models" \
  qwen25-vl-vllm \
  --api-key my-secret-key
```

Use a different port:

```bash
docker run --rm \
  --gpus all \
  --ipc=host \
  -p 8001:8001 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$(pwd)/models:/models" \
  qwen25-vl-vllm \
  --port 8001
```

Use download-only mode:

```bash
docker run --rm \
  --gpus all \
  --ipc=host \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$(pwd)/models:/models" \
  qwen25-vl-vllm \
  --mode download
```

## Notes

- The first start will take time because it downloads the model into `/models/Qwen2.5-VL-7B-Instruct`.
- If the model requires more memory than available, lower concurrency with `--max-num-seqs` or adjust dtype and GPU settings.
