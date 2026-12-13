"""Minimal NVIDIA API (integrate.api.nvidia.com) chat client.

Reads NVIDIA_API_KEY from the environment, falling back to .env.local in the project root.

Usage:
    python scripts/nvidia_chat.py "Explain month-end flux analysis in two lines"
    python scripts/nvidia_chat.py "What is in this image?" --image https://example.com/pic.jpg
    python scripts/nvidia_chat.py "hi" --no-stream
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env.local"


def load_api_key(env_file: Path = ENV_FILE) -> str:
    """Return NVIDIA_API_KEY from the environment or from env_file (KEY=value lines)."""
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if key:
        return key
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "NVIDIA_API_KEY":
                key = value.strip().strip('"').strip("'")
                if key:
                    return key
    raise RuntimeError(f"NVIDIA_API_KEY not found in the environment or in {env_file}")


def build_payload(prompt: str, image_url: str | None, model: str, stream: bool) -> dict:
    content: list[dict] = [{"type": "text", "text": prompt}]
    if image_url:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1024,
        "seed": 0,
        "stream": stream,
        "reasoning_effort": "low",
    }


def print_stream(response: requests.Response) -> None:
    """Print content deltas from a server-sent-events response as they arrive."""
    for raw in response.iter_lines():
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        choices = json.loads(data).get("choices") or [{}]
        text = choices[0].get("delta", {}).get("content")
        if text:
            print(text, end="", flush=True)
    print()


def chat(prompt: str, image_url: str | None = None, model: str = DEFAULT_MODEL, stream: bool = True) -> None:
    headers = {
        "Authorization": f"Bearer {load_api_key()}",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    payload = build_payload(prompt, image_url, model, stream)
    response = requests.post(INVOKE_URL, headers=headers, json=payload, stream=stream, timeout=120)
    if not response.ok:
        sys.exit(f"HTTP {response.status_code}: {response.text[:500]}")
    if stream:
        print_stream(response)
    else:
        print(response.json()["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt")
    parser.add_argument("--image", help="optional image URL to send with the prompt")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()
    chat(args.prompt, args.image, args.model, stream=not args.no_stream)


if __name__ == "__main__":
    main()
