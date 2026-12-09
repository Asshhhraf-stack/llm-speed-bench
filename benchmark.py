"""Benchmark any OpenAI-compatible chat completions endpoint.

Measures time to first token (TTFT), generation speed (tokens/s),
total latency and output tokens, averaged over several runs.
Providers are defined in providers.json (see README).
"""
import argparse
import json
import os
import re
import time

import requests
from dotenv import load_dotenv

ENV_REF = re.compile(r"\$\{(\w+)\}")


def expand(value):
    """Replace ${VAR} with its environment value. Returns None if any VAR is unset/empty."""
    if value is None:
        return None
    missing = []

    def sub(m):
        v = os.getenv(m.group(1))
        if not v:
            missing.append(m.group(1))
            return ""
        return v

    out = ENV_REF.sub(sub, str(value))
    return None if missing else out


def stream_once(session, url, payload):
    """One streamed request. Returns (ttft, tok_per_s, total, tokens) or None on HTTP 429."""
    start = time.perf_counter()
    first = None
    text = ""
    tokens = None
    with session.post(f"{url.rstrip('/')}/chat/completions", json=payload,
                      stream=True, timeout=(10, 300)) as resp:
        if resp.status_code == 429:
            return None
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            # Reasoning models may stream thinking tokens in a separate field.
            piece = (delta.get("content") or delta.get("reasoning")
                     or delta.get("reasoning_content"))
            if piece:
                if first is None:
                    first = time.perf_counter()
                text += piece
            usage = chunk.get("usage")
            if usage and usage.get("completion_tokens"):
                tokens = usage["completion_tokens"]
    end = time.perf_counter()
    if tokens is None:  # provider did not report usage; rough estimate
        tokens = max(1, len(text) // 4)
    ttft = (first or end) - start
    gen_time = max(end - (first or start), 1e-6)
    return ttft, tokens / gen_time, end - start, tokens


def run_once(session, url, payload, retries=3, wait=60):
    for attempt in range(retries + 1):
        result = stream_once(session, url, payload)
        if result is not None:
            return result
        if attempt == retries:
            raise RuntimeError("HTTP 429: still rate limited after retries")
        print(f"    (rate limited, waiting {wait}s...)", flush=True)
        time.sleep(wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="providers.json", help="providers config file")
    parser.add_argument("--prompt", help="override prompt from config")
    parser.add_argument("--runs", type=int, help="measured runs per provider")
    parser.add_argument("--max-tokens", type=int, help="max output tokens")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="only run providers whose name contains any of these (case-insensitive)")
    args = parser.parse_args()

    load_dotenv()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    prompt = args.prompt or cfg.get("prompt", "Explain what is AI in 200 words.")
    runs = args.runs or cfg.get("runs", 3)
    max_tokens = args.max_tokens or cfg.get("max_tokens", 256)
    providers = cfg["providers"]
    if args.only:
        wanted = [w.lower() for w in args.only]
        providers = [p for p in providers if any(w in p["name"].lower() for w in wanted)]

    width = max([15] + [len(p["name"]) + 2 for p in providers])
    print(f"Prompt: {prompt!r} | runs: {runs} (+1 warmup) | max_tokens: {max_tokens}\n")
    print(f"{'Provider':<{width}}{'Model':<22}{'TTFT (s)':>10}{'tok/s':>10}{'Total (s)':>11}{'Tokens':>8}")

    for p in providers:
        name = p["name"]
        url = expand(p.get("base_url"))
        model = expand(p.get("model"))
        key = expand(p["api_key"]) if "api_key" in p else "none"
        if not url or not model or not key:
            print(f"{name:<{width}}(skipped: missing base_url/model/api_key in env)")
            continue

        session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {key}"})
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            run_once(session, url, payload)  # warmup (model load, connection setup)
            results = [run_once(session, url, payload) for _ in range(runs)]
        except Exception as e:
            print(f"{name:<{width}}ERROR: {e}")
            continue

        avg = [sum(r[i] for r in results) / runs for i in range(4)]
        print(f"{name:<{width}}{model[:21]:<22}{avg[0]:>10.2f}{avg[1]:>10.1f}{avg[2]:>11.2f}{avg[3]:>8.0f}")


if __name__ == "__main__":
    main()
