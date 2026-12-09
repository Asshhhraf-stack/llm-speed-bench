# openai-compat-bench

A small Python script that benchmarks **any OpenAI-compatible chat completions endpoint**, including Ollama, vLLM, llama.cpp server, LM Studio, Cerebras, Groq, OpenRouter, Together and others. For each provider it streams the same prompt several times and reports:

| Metric | Meaning |
|---|---|
| **TTFT (s)** | Time to first token: how long until the first token arrives |
| **tok/s** | Generation speed: output tokens ÷ time from first to last token |
| **Total (s)** | End-to-end latency for the full response |
| **Tokens** | Output tokens (from the provider's `usage`, or estimated if not reported) |

Each provider gets one warmup request (not counted), followed by `runs` measured requests. The table shows the average of the measured runs.

## My comparison: local Ollama vs Cerebras vs Groq

I wrote this to see how my own self-hosted Ollama compares with the two fastest cloud inference providers, all running the same **Qwen 3.8 27B** model.

Run on 2026-12-09. Prompt: `"Explain what is AI in 200 words."`, `max_tokens=256`, 3 runs + 1 warmup.

```
Provider        Model                   TTFT (s)     tok/s  Total (s)  Tokens
Ollama (local)  qwen3.8:27b                 0.19      77.3       3.51     256
Cerebras        qwen-3.8-27b                0.45    3134.7       0.54     256
Groq            qwen/qwen3.8-27b            0.31     511.9       0.80     254
```

What the numbers show:

- **Cerebras** has by far the highest throughput at about 3,100 tok/s, roughly 40× local Ollama. A full 256-token answer arrives in about half a second.
- **Groq** runs at about 510 tok/s, about 6× slower than Cerebras but still about 6.5× faster than local.
- **Local Ollama** has the **lowest TTFT** (0.19 s) because there's no network round trip. Generation speed, however, is limited by local hardware, so the full answer takes about 3.5 s. Your local numbers will depend on your GPU.

Results depend on your network, region, time of day, provider load, and (for local) your GPU, so run it yourself.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys / URLs
python benchmark.py
```

## Benchmark your own providers

All providers are defined in [`providers.json`](providers.json). Add any OpenAI-compatible endpoint:

```json
{
  "name": "OpenRouter",
  "base_url": "https://openrouter.ai/api/v1",
  "model": "qwen/qwen3.8-27b",
  "api_key": "${OPENROUTER_API_KEY}"
}
```

- `base_url` is the URL **before** `/chat/completions`, usually ending in `/v1`.
- `${VAR}` is read from your environment or `.env`, which keeps secrets out of the config. You can use it in any field.
- `api_key` is optional. Leave it out for local servers that don't need one.
- If a referenced variable isn't set, that provider is **skipped** instead of failing.

The top-level `prompt`, `runs` and `max_tokens` set the defaults for every provider.

## CLI options

```bash
python benchmark.py --runs 5 --max-tokens 512
python benchmark.py --prompt "Write a haiku about GPUs."
python benchmark.py --only groq cerebras        # filter providers by name
python benchmark.py --config my-providers.json  # use a different config
```

## Notes

- Rate limits (HTTP 429) are retried up to 3 times with a 60 s wait.
- For reasoning models, streamed thinking tokens (`reasoning` / `reasoning_content`) count toward TTFT and tok/s, because they are real generated tokens.
- If a provider doesn't return `usage` in the stream, the token count is estimated as `characters / 4`.
- To compare providers fairly, use the same model (and quantization, if you can) on every provider.
