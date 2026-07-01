#!/usr/bin/env python3

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Qwen2.5-VL-7B-Instruct and serve it with vLLM's OpenAI-compatible API."
    )
    parser.add_argument(
        "--mode",
        choices=("download", "serve", "download-and-serve"),
        default="download-and-serve",
        help="Whether to only download, only serve, or do both.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="Hugging Face model id to download and serve.",
    )
    parser.add_argument(
        "--model-dir",
        default="models/Qwen2.5-VL-7B-Instruct",
        help="Local directory for the downloaded model.",
    )
    parser.add_argument(
        "--served-model-name",
        default="qwen2.5-vl-7b",
        help="Model name exposed by the OpenAI-compatible API.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host for the vLLM server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the vLLM server.")
    parser.add_argument(
        "--api-key",
        default="local-qwen",
        help="API key required by the vLLM server.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="vLLM dtype, for example bfloat16, float16, or auto.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory vLLM may use.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs to shard the model across.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=4,
        help="Maximum concurrent sequences.",
    )
    parser.add_argument(
        "--max-images-per-prompt",
        type=int,
        default=4,
        help="Maximum images accepted in a single prompt.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass through --trust-remote-code to vLLM if the model requires it.",
    )
    return parser.parse_args()


def require_module(module_name: str, package_name: str) -> None:
    try:
        __import__(module_name)
    except ImportError:
        print(
            f"Missing dependency: install `{package_name}` first.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def require_command(command: str) -> None:
    if shutil.which(command):
        return
    print(f"Missing command: `{command}` is not installed or not on PATH.", file=sys.stderr)
    raise SystemExit(1)


def download_model(model_id: str, model_dir: Path) -> Path:
    require_module("huggingface_hub", "pip install huggingface_hub")

    from huggingface_hub import snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = snapshot_download(
        repo_id=model_id,
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return Path(downloaded_path)


def serve_model(args: argparse.Namespace, model_dir: Path) -> int:
    require_command("vllm")

    command = [
        "vllm",
        "serve",
        str(model_dir),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--api-key",
        args.api_key,
        "--served-model-name",
        args.served_model_name,
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--limit-mm-per-prompt",
        f"image={args.max_images_per_prompt}",
    ]

    if args.trust_remote_code:
        command.append("--trust-remote-code")

    print("Starting vLLM server:")
    print(" ".join(command))
    return subprocess.call(command)


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()

    if args.mode in {"download", "download-and-serve"}:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            print(
                "HF_TOKEN is not set. If the model or rate limits require auth, export it before downloading.",
                file=sys.stderr,
            )
        downloaded_path = download_model(args.model_id, model_dir)
        print(f"Downloaded {args.model_id} to {downloaded_path}")

    if args.mode in {"serve", "download-and-serve"}:
        if not model_dir.exists():
            print(
                f"Model directory does not exist: {model_dir}. Run with --mode download first.",
                file=sys.stderr,
            )
            return 1
        return serve_model(args, model_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
