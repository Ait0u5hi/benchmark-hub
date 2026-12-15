# Bench tools

Two tiers, both against any OpenAI-compatible endpoint (vLLM, llama.cpp `llama-server`,
SGLang, and so on):

- **Quick probes** (`engine_sweep.sh`, `prefix_cache_probe.sh`): no dependencies beyond
  `bash`, `curl` and `python3`, single run, for a first look.
- **Serving bench** (`std-bench.py`, `quality-gsm8k50.py`, `promotion-gate.py`): repeated,
  cache-salted measurements written as rows in the [serving row format](../schema/README.md),
  a quality guard, and a gate that decides whether a candidate setup beats a baseline. Use
  this tier before changing what you serve.

## Serving bench

```
export BENCH_BASE_URL=http://${SERVER_HOST}:8000     # the server; never commit a real address
# optional: a key if the server requires one (never commit it), and for energy per token,
# restart detection and foreign-request counts, where the server runs:
export BENCH_API_KEY=$(cat ${KEY_FILE})
export BENCH_SSH=${USER}@${SERVER_HOST} BENCH_CONTAINER=<docker container of the server>

bench/std-bench.py --model <name> --label baseline --tokenizer <hf dir> --engine llama.cpp-b9552 \
    --spec off --config-sha <hash of the serving flags> --conc 1,3 --shapes short --reps 3 \
    --out results/<study>/rows.jsonl --resdir results/<study>/raw
bench/quality-gsm8k50.py --model <name> --label baseline --out results/<study>/quality.jsonl
# change the setup, run both again with --label candidate, on a later day for the fresh-day rule, then:
bench/promotion-gate.py --rows results/<study>/rows.jsonl --quality results/<study>/quality.jsonl \
    --baseline baseline --candidate candidate
```

`std-bench.py` drives `vllm bench serve` (install `vllm` and `pandas` in a separate venv and
pass it with `--vllm` or `VLLM_BENCH`). Its docstring explains bench protocol 2: a fixed,
length-stratified prompt subset per cell and a unique salt per request, so no rep or arm is
served from another's prompt cache. The gate answers PROMOTE, HOLD or INVALID and prints why;
it refuses fewer than 3 reps per arm, unchanged fingerprints, random prompts for speculative
decoding, and cells that were never checked for foreign requests. Every tool has `--self-test`;
`make check` runs them all.

`data/gsm8k50.json` is the first 50 problems of the GSM8K test split, under the MIT licence in
[`data/GSM8K-LICENSE`](data/GSM8K-LICENSE).

## Quick probes

### `engine_sweep.sh`: concurrency throughput

Fires N concurrent completion requests and reports aggregate + per-stream decode tok/s
at each concurrency level. If the server returns native llama.cpp `timings`, it also
reports the MTP draft accept rate.

```
engine_sweep.sh <completions_url> <model_name> ["1 3 6"] [n_predict]
```

Example:
```
engine_sweep.sh http://localhost:8100/v1/completions qwen38-vllm "1 3 6" 200
```

Sample output:
```
== engine_sweep: qwen38-vllm @ http://localhost:8100/v1/completions (n_predict=200) ==
N= 1 | wall= 22.4s | gen_tokens=  200 | AGG=   8.9 tok/s | per-stream~  8.9
N= 3 | wall= 22.1s | gen_tokens=  600 | AGG=  27.2 tok/s | per-stream~  9.1
N= 6 | wall= 23.3s | gen_tokens= 1200 | AGG=  51.4 tok/s | per-stream~  8.6
```

Aggregate = total generated tokens / wall clock of the whole concurrent batch. It reads
`usage.completion_tokens` (OpenAI shape) and falls back to `timings.predicted_n`
(llama.cpp native), so the same script scores every engine comparably.

### `prefix_cache_probe.sh`: shared-prefix TTFT

Sends a long shared prefix twice with different suffixes at `max_tokens=1` to isolate
prefill. With prefix caching (vLLM `--enable-prefix-caching`) or RadixAttention (SGLang)
enabled, the warm request skips prefill and returns far faster.

```
prefix_cache_probe.sh <completions_url> <model_name> [prefix_repeats]
```

Example and sample output:
```
$ prefix_cache_probe.sh http://localhost:8100/v1/completions qwen38-vllm 180
shared prefix ~3285 tokens
cold prefill (first sight of prefix): 7.0s
warm prefill (prefix cached, new suffix): 1.4s
speedup: 5.0x faster TTFT on cache hit
```

The prefix is synthetic (a repeated instruction sentence); prefill cost depends on token
count, not content, so this is a valid TTFT probe. Do not read its decode throughput.

### Notes on fair comparison

- Use the same `n_predict`, context length, and sampling across engines.
- Run one engine at a time; a 27B model reserves most of the board's memory.
- Numbers are single-board, single-run. Re-run and average for anything load-bearing.
