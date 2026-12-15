# Serving row format

[`serving-bench-row.schema.json`](serving-bench-row.schema.json) describes one measured cell of a
serving benchmark: one serving setup (`label`) at one request shape and one concurrency, one
repetition. A study keeps its rows in `rows.jsonl`, one JSON object per line, so any tool can read
results from any study the same way.

The required fields are what a comparison between two setups needs:

| Field | Meaning |
|---|---|
| `label` | the setup under test |
| `shape`, `conc` | request shape (such as `short` = 512 in / 512 out) and concurrent requests |
| `out_tps` | aggregate output tokens per second |
| `engine`, `spec`, `config_sha` | engine and version, speculative decoding on or off, a hash of the serving config |
| `dataset`, `date_utc`, `rep` | prompt set, the day it ran, and which repetition of the cell this is |
| `bench_protocol` | the version of the measuring rules the row follows |

Latency percentiles (`p50_ttft_ms`, `p99_tpot_ms` and so on), energy per output token, cache state
and the foreign-request count are optional. Other fields are allowed.

Check rows with:

```
python3 tools/check_rows.py results/<study>/rows.jsonl
make check            # self-tests, then every results/*/rows*.jsonl
```

Besides the schema, the checker refuses home-directory paths and private IPv4 addresses in any
value: write those as placeholders such as `${AGX_HOST}` or `${MODEL_DIR}`.

Studies written before this format keep their prose and raw logs; only new ones ship `rows.jsonl`.
