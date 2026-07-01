FROM vllm/vllm-openai:latest

WORKDIR /app

RUN pip install --no-cache-dir huggingface_hub

COPY serve_qwen25_vl_vllm.py /app/serve_qwen25_vl_vllm.py

EXPOSE 8000

ENTRYPOINT ["python3", "/app/serve_qwen25_vl_vllm.py"]
CMD ["--mode", "download-and-serve", "--model-dir", "/models/Qwen2.5-VL-7B-Instruct"]
