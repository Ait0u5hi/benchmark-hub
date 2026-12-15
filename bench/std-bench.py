#!/usr/bin/env python3
"""Standard serving bench: `vllm bench serve` (the de-facto engine-neutral client) + an optional GPU power sampler.

usage: std-bench.py --model NAME --label LABEL --tokenizer DIR --engine E --spec on|off --config-sha SHA
                    [--base-url URL] [--dataset random|custom:PATH.jsonl] [--conc 1,2,3,4] [--shapes short,agent]
                    [--reps N] [--cache-state warm-system|cold] [--vllm BIN] [--env-file FILE] [--out ROWS.jsonl]
                    [--resdir DIR] [--cell-dir DIR] [--dry-run]
       std-bench.py --self-test

Where the server is (environment variables; never commit real values):
  BENCH_BASE_URL   the server's OpenAI-compatible base URL (or --base-url). Required.
  BENCH_SSH        optional user@host of the machine that runs the server. With it the bench samples GPU power with
                   nvidia-smi (energy per output token) and reads the server log.
  BENCH_CONTAINER  optional Docker container of the server on BENCH_SSH. With it the bench records when the server
                   and the model process started (a restart mid-run STOPs) and counts the requests the server
                   finished during each cell, so live traffic mixed into a measurement is caught.
  BENCH_LOG_DONE   the server-log line that marks one finished request (default: llama.cpp's "stop processing").
  BENCH_BUSY_CMD   optional shell command that exits non-zero while other work must not share the server.
  BENCH_API_KEY    optional key for a server that requires one: sent as "Authorization: Bearer" on the warm-up
                   requests and passed to the client as OPENAI_API_KEY (vllm bench serve reads that). Never printed.
Without BENCH_SSH and BENCH_CONTAINER those fields are recorded as null, and promotion-gate.py says a cell was never
checked for foreign requests instead of passing it.

Shapes: short = 512 in / 512 out (comparable with public numbers); agent = 20000 in / 1500 out (a long agent turn).
With --dataset custom:PATH the prompts come from the JSONL file ({"prompt": ...} per line) and only the output length
is taken from the shape. Every row records what promotion-gate.py needs: dataset (+ sha256 of a custom file),
date_utc, rep, engine, spec, config_sha; rows follow schema/serving-bench-row.schema.json. Speculative engines must
be compared on natural text: random-token prompts distort draft acceptance in a direction that depends on the
drafter (NVIDIA SPEED-Bench finds a ~23% overstatement for some drafters).

Bench protocol 2 (natural-text datasets; found when reps hit the server's prompt cache and TTFT fell 13.8 s -> 1.0 s
between reps):
- Each cell sends a FIXED subset of the set, stratified by prompt length (terciles), identical for every rep and every
  arm (row field prompt_idx): reps differ only by run noise, and arms are like-for-like.
- Each request carries a unique salt (row field salt = the cell's tag), the AIPerf cache-bust / MLPerf cache-salting
  idea: nothing after the salt can match an earlier rep's or arm's cached copy, so no restart is needed between arms.
  warm-system (default): the salt follows the rendered system block and the next turn's header, and that shared
  prefix is sent once per cell with max_tokens 1 before measuring; the system+tools prefix is cached as in real agent
  traffic and the conversation is always cold. cold: the salt opens the system block and nothing is warmed.
  warm-system is engine-dependent: a cell warms 3-4 distinct system blocks into llama.cpp's per-slot cache, while a
  global prefix cache (SGLang radix) keeps them all. Compare different engines under cold, not warm-system.
- Rendered prompts are sent as they are (--skip-chat-template; the client otherwise wraps each one in a second user
  turn), greedily (--temperature 0: vllm 0.20 no longer defaults to greedy, and sampled text changes draft
  acceptance), unshuffled and never oversampled. --seed has no effect on custom datasets.
- After each cell the server log is counted: requests finished during the cell minus the ones the bench sent is
  foreign_requests (live traffic mixed into the measurement; the gate refuses anything but 0). A cell with foreign
  requests is a failed measurement: its row goes to <out>.rejected.jsonl (evidence, never a rep), the bench waits for
  a 5-minute quiet window and re-measures the cell (--cell-retries, default 3).
- Rows record the client (program name + vllm version), the container and model-process start times (probed per
  cell; a change mid-run STOPs), started_at, and completed; a cell with any failed request STOPs instead of becoming
  a rep.

Reports output tok/s, TTFT / TPOT / ITL / E2E at p50 and p99, goodput at TTFT <= 30 s and TPOT <= 50 ms, and J per
output token. Model output text is dropped from the saved raw result (it can carry whatever the prompts held).
--ignore-eos forces every request to the shape's output length, which keeps arms comparable but decodes past the
natural end. With BENCH_CONTAINER set the bench waits (up to --quiet-wait-min) for a server that finished no request
for 5 minutes (BENCH_SKIP_RECENT=1 skips only that wait, e.g. right after a deploy's own health check). It never
sends a model-loading query.
"""
import argparse, datetime, hashlib, json, os, random, re, secrets, shlex, shutil, signal, subprocess, sys, tempfile, threading, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = {"short": (512, 512), "agent": (20000, 1500)}
PROTOCOL = 2
ASSIGN_SEED = 20260929
TINY = os.path.join(HERE, "fixtures", "promotion-gate", "tiny-natural.jsonl")
SYS_END = "<|im_end|>\n"
TURN = re.compile(r"<\|im_start\|>[a-z]+\n")


def bench_env():
    """Where the server is, from the environment (see the module docstring). Empty values mean "not configured"."""
    return {"HOST_SSH": os.environ.get("BENCH_SSH", ""), "CONTAINER": os.environ.get("BENCH_CONTAINER", ""),
            "BASE_URL": os.environ.get("BENCH_BASE_URL", ""),
            "LOG_DONE": os.environ.get("BENCH_LOG_DONE", "stop processing")}


def host_logs(hv):
    """True when the bench can read the server's container: start times, request counts, the quiet check."""
    return bool(hv["HOST_SSH"] and hv["CONTAINER"])


def natural_source(spec, label=None):
    """(path, recorded dataset name, sha256) for a natural-text --dataset; None for random. label replaces the recorded
    name, so a frozen set keeps one name wherever its file lives."""
    if spec == "random":
        return None
    if spec.startswith("custom:"):
        path = spec[len("custom:"):]
        if not path.endswith(".jsonl") or not os.path.exists(path):
            sys.exit(f"STOP: custom dataset must be an existing .jsonl file: {path}")
        return path, label or "custom:" + os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()
    sys.exit(f"STOP: --dataset must be random or custom:PATH.jsonl, not {spec!r}")


def load_prompts(path):
    prompts = [json.loads(line)["prompt"] for line in open(path) if line.strip()]
    rendered = {p.startswith("<|im_start|>") for p in prompts}
    if len(rendered) != 1:
        sys.exit(f"STOP: {path} mixes chat-rendered and plain prompts; a set is one or the other")
    return prompts, rendered.pop()


def assign(prompts, n, seed=ASSIGN_SEED):
    """n prompt indices stratified by length terciles, fixed for (set, n, seed), so every rep and every arm sends the
    same subset. n = 3 takes 1/1/1, n = 4 takes 1/2/1, n = 6 takes 2/2/2; a short tercile spills to the next."""
    if n > len(prompts):
        sys.exit(f"STOP: a cell needs {n} prompts and the set has {len(prompts)}")
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    k = len(order)
    sizes = [k // 3 + (1 if t < k % 3 else 0) for t in range(3)]
    terciles, start = [], 0
    for s in sizes:
        t = order[start:start + s]
        random.Random(f"{seed}-{start}").shuffle(t)
        terciles.append(t); start += s
    want = [n // 3] * 3
    for t in (1, 0, 2)[:n % 3]:
        want[t] += 1
    picked, owed = [], 0
    for t in range(3):
        need = want[t] + owed
        got = terciles[t][:need]
        picked += got; owed = need - len(got)
        terciles[t] = terciles[t][len(got):]
    for t in range(3):  # a short last tercile spills back to the earlier ones
        got = terciles[t][:owed]
        picked += got; owed -= len(got)
    return sorted(picked)


def salt_prompt(prompt, tag, cache_state, rendered):
    """(salted prompt, shared prefix to warm or None). warm-system: the salt follows the rendered system block and the
    next turn's header, so that prefix stays shareable and nothing after it can match another rep's or arm's copy.
    cold: the salt opens the system block. A plain (unrendered) prompt has no system block: the salt leads."""
    mark = f"[bench-salt {tag}]\n"
    if not rendered:
        return mark + prompt, None
    if not prompt.startswith("<|im_start|>system\n"):
        sys.exit("STOP: a rendered prompt that does not open with a system block; the salt would land too late")
    if cache_state == "cold":
        head = len("<|im_start|>system\n")
        return prompt[:head] + mark + prompt[head:], None
    end = prompt.find(SYS_END)
    m = TURN.match(prompt, end + len(SYS_END)) if end >= 0 else None
    if not m:
        sys.exit("STOP: a rendered prompt without a system block followed by a turn header; cannot place the salt")
    return prompt[:m.end()] + mark + prompt[m.end():], prompt[:m.end()]


def write_cell(prompts, idx, tag, cache_state, rendered, cell_dir):
    """Write the cell's salted subset (private, mode 0600) and return (path, prefixes to warm)."""
    path, warm = os.path.join(cell_dir, f"cell-{tag}.jsonl"), []
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        for j, i in enumerate(idx):
            p, pre = salt_prompt(prompts[i], f"{tag}-{j}", cache_state, rendered)
            f.write(json.dumps({"prompt": p}) + "\n")
            if pre is not None and pre not in warm:
                warm.append(pre)
    return path, warm


def auth_headers():
    """Request headers for the server: JSON, plus the bearer key when BENCH_API_KEY is set."""
    h = {"Content-Type": "application/json"}
    if os.environ.get("BENCH_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    return h


def client_env(env_file):
    """Environment for every client call: a venv's torch may need the worker's LD_LIBRARY_PATH (libcudnn.so.9), and a
    server with a key needs it as OPENAI_API_KEY."""
    env = dict(os.environ)
    if os.environ.get("BENCH_API_KEY"):
        env["OPENAI_API_KEY"] = os.environ["BENCH_API_KEY"]
    if env_file:
        for line in open(env_file):
            if line.startswith("LD_LIBRARY_PATH="):
                env["LD_LIBRARY_PATH"] = line.strip().split("=", 1)[1].strip("'\"")
    return env


def last_line(text):
    lines = [x for x in (text or "").strip().splitlines() if x.strip()]
    return lines[-1] if lines else "(no output)"


def client_preflight(a, env, natural):
    """The client's vllm version, or STOP. For a natural-text dataset, also load the tiny fixture as a custom dataset
    against a closed local port: a client that cannot read custom datasets (no pandas) fails here, not mid-run."""
    try:
        r = subprocess.run([a.vllm, "--version"], capture_output=True, text=True, env=env, timeout=300)
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired) as e:
        sys.exit(f"STOP: bench client {a.vllm} does not run: {e}")
    version = last_line(r.stdout) if r.returncode == 0 else None
    if not version or not re.match(r"\d+\.\d+", version):
        sys.exit(f"STOP: bench client {a.vllm} does not run (--env-file for its libraries?): {last_line(r.stderr)}")
    if natural:
        # A closed local port refuses at once (a TEST-NET address would black-hole until the timeout).
        try:
            r = subprocess.run([a.vllm, "bench", "serve", "--backend", "openai", "--base-url", "http://127.0.0.1:9",
                                "--endpoint", "/v1/completions", "--model", a.model, "--tokenizer", a.tokenizer,
                                "--dataset-name", "custom", "--dataset-path", TINY, "--custom-output-len", "8",
                                "--num-prompts", "1", "--ready-check-timeout-sec", "0"],
                               capture_output=True, text=True, env=env, timeout=600)
        except subprocess.TimeoutExpired:
            sys.exit(f"STOP: bench client {a.vllm} preflight did not finish in 600 s")
        out = r.stdout + r.stderr
        bad = re.search(r"(ModuleNotFoundError|ImportError|No module named)[^\n]*", out)
        if bad:
            sys.exit(f"STOP: bench client {a.vllm} cannot read a custom dataset: {bad.group(0)} "
                     "(use a separate venv with vllm and pandas for the client; never install into the serving venv)")
        if "Starting initial single prompt test run" not in out:
            sys.exit(f"STOP: bench client {a.vllm} did not get past loading the dataset: {last_line(r.stderr)}")
    return version


def remote(hv, cmd, timeout=60):
    if not hv["HOST_SSH"]:
        return None
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", hv["HOST_SSH"], cmd], capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def server_facts(hv, model):
    """(container start time, model process start time): the server state a row was measured on. A router reload
    (e.g. its 10 s load-kill) starts a new model process. /models 'created' is the response time, not a load time."""
    if not host_logs(hv):
        return None, None
    started = remote(hv, f"docker inspect --format '{{{{.State.StartedAt}}}}' {hv['CONTAINER']}")
    top = remote(hv, f"docker top {hv['CONTAINER']} -eo pid,lstart,args") or ""
    procs = [line for line in top.splitlines() if f"--alias {model} " in line + " "]
    loaded = " ".join(procs[0].split()[1:6]) if len(procs) == 1 else None
    return started, loaded


def finished_requests(hv, since, until):
    if not host_logs(hv):
        return None
    n = remote(hv, f"docker logs --since {since} --until {until} {hv['CONTAINER']} 2>&1 | grep -cF {shlex.quote(hv['LOG_DONE'])} || true")
    return int(n) if n and n.isdigit() else None


def rejected_path(out):
    return (out[:-len(".jsonl")] if out.endswith(".jsonl") else out) + ".rejected.jsonl"


def wait_quiet(hv, max_wait_s):
    """Wait until the server finished no request for 5 minutes (the bench is idle meanwhile, so any is foreign)."""
    if not host_logs(hv):
        return
    t_end = time.time() + max_wait_s
    while True:
        n = remote(hv, f"docker logs --since 5m {hv['CONTAINER']} 2>&1 | grep -cF {shlex.quote(hv['LOG_DONE'])} || true")
        if n == "0":
            return
        if time.time() > t_end:
            sys.exit(f"STOP: {hv['HOST_SSH']} did not go quiet for 5 min within {max_wait_s // 60} min; re-run later")
        print(f"waiting for a quiet server ({n} requests in the last 5 min)", flush=True)
        time.sleep(60)


def quiet_or_die(hv, max_wait_s):
    """STOP while BENCH_BUSY_CMD says other work is using the server; otherwise wait for a 5-minute quiet server."""
    busy = os.environ.get("BENCH_BUSY_CMD")
    if busy and subprocess.run(["bash", "-c", busy]).returncode != 0:
        sys.exit("STOP: BENCH_BUSY_CMD reports the server busy")
    if os.environ.get("BENCH_SKIP_RECENT") != "1":
        wait_quiet(hv, max_wait_s)


def sampler(ssh, stop, samples):
    if not ssh:
        return
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", ssh,
                          "nvidia-smi --query-gpu=power.draw,clocks_throttle_reasons.active,temperature.gpu "
                          "--format=csv,noheader,nounits -lms 1000"], stdout=subprocess.PIPE, text=True)
    while not stop.is_set():
        line = p.stdout.readline()
        if not line:
            break
        w, mask, t = [x.strip() for x in line.split(",")]
        samples.append((float(w), int(mask, 16), float(t)))
    p.terminate()


def warm(base_url, model, prefixes):
    """Send each shared prefix once (max_tokens 1, greedy) so the cell starts from the system prefix cached."""
    for p in prefixes:
        body = json.dumps({"model": model, "prompt": p, "max_tokens": 1, "temperature": 0}).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/v1/completions", body, auth_headers())
        try:
            urllib.request.urlopen(req, timeout=900).read()
        except OSError as e:
            sys.exit(f"STOP: the warm-up request failed: {e}")


def next_rep(out, label, shape, conc, date):
    """1 + the number of rows already recorded for this label/shape/conc on this UTC date."""
    if not os.path.exists(out):
        return 1
    n = 0
    for line in open(out):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        n += (r.get("label"), r.get("shape"), r.get("conc"), r.get("date_utc")) == (label, shape, conc, date)
    return n + 1


def prompt_count(shape, conc):
    return max(3, 2 * conc) if shape == "agent" else max(8, 4 * conc)


def build_cmd(a, base_url, shape, conc, fname, cell_path=None, rendered=False):
    inp, outl = SHAPES[shape]
    n = prompt_count(shape, conc)
    if cell_path is None:
        # Unique seed per cell + no warm-up: with the default seed every random cell reused the same prompts and the
        # warm-up re-sent prompt 1, so engines with a prompt cache served some TTFTs from cache (found 2026-09-28).
        dargs = ["--dataset-name", "random", "--random-input-len", str(inp), "--random-output-len", str(outl),
                 "--seed", str(time.time_ns() % 2**31)]
    else:
        dargs = ["--dataset-name", "custom", "--dataset-path", cell_path, "--custom-output-len", str(outl),
                 "--disable-shuffle", "--no-oversample"] + (["--skip-chat-template"] if rendered else [])
    cmd = [a.vllm, "bench", "serve", "--backend", "openai", "--base-url", base_url, "--endpoint", "/v1/completions",
           "--model", a.model, "--tokenizer", a.tokenizer, *dargs, "--ignore-eos", "--temperature", "0",
           "--num-warmups", "0", "--ready-check-timeout-sec", "0", "--save-detailed",
           "--num-prompts", str(n), "--max-concurrency", str(conc),
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,99",
           "--goodput", "ttft:30000", "tpot:50", "--save-result", "--result-dir", a.resdir, "--result-filename", fname]
    return cmd, n


def cell(a, ctx, shape, conc):
    hv, base_url, src = ctx["hv"], ctx["base_url"], ctx["src"]
    inp, outl = SHAPES[shape]
    fname = f"{a.label}-{shape}-c{conc}-{int(time.time())}.json"
    n = prompt_count(shape, conc)
    tag = secrets.token_hex(6)
    cell_path, prefixes, idx = None, [], None
    if src:
        idx = assign(ctx["prompts"], n)
        cell_path, prefixes = write_cell(ctx["prompts"], idx, tag, ctx["cache_state"], ctx["rendered"], ctx["cell_dir"])
    try:
        cmd, n = build_cmd(a, base_url, shape, conc, fname, cell_path, ctx["rendered"])
        if a.dry_run:
            print(" ".join(cmd))
            if src:
                print(f"# cell {shape} c={conc}: prompt_idx={idx} salt={tag} cache_state={ctx['cache_state']} "
                      f"warmups={len(prefixes)}")
            return True
        t_start = remote(hv, "date +%s.%N")
        w0 = time.time()
        if prefixes:
            warm(base_url, a.model, prefixes)
        warm_s = round(time.time() - w0, 1)
        # probed after the warm-up (a lazily loaded router child exists by then) and again after the cell
        facts = server_facts(hv, a.model)
        if host_logs(hv) and (None in facts or (ctx["server"] and facts != ctx["server"])):
            sys.exit(f"STOP: server state unknown or changed mid-run ({ctx['server']} -> {facts}): a restart or model "
                     "reload between cells (or no loaded model: send it one request first); start a new run")
        ctx["server"] = facts
        stop, samples = threading.Event(), []
        th = threading.Thread(target=sampler, args=(hv["HOST_SSH"], stop, samples), daemon=True)
        th.start(); time.sleep(1.5)
        t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=ctx["env"]); wall = time.time() - t0
        stop.set(); th.join(3)
        time.sleep(1)  # let the server log the last release before counting
        t_end = remote(hv, "date +%s.%N")
        after = server_facts(hv, a.model)
        if after != facts:
            sys.exit(f"STOP: the server restarted or reloaded the model during the cell ({facts} -> {after}); "
                     "no row written")
    finally:
        if cell_path and os.path.exists(cell_path):
            os.remove(cell_path)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit(f"STOP: vllm bench serve failed ({a.label} {shape} c={conc})")
    logged = finished_requests(hv, t_start, t_end) if t_start and t_end else None
    expected = n + len(prefixes)
    foreign = logged - expected if logged is not None and logged >= expected else None
    if foreign is None and host_logs(hv):
        print(f"WARNING: could not account for the cell's requests (server log {logged}, sent {expected}); "
              "foreign_requests recorded as unknown", file=sys.stderr)
    rawp = os.path.join(a.resdir, fname)
    res = json.load(open(rawp))
    if res.get("completed") != n or res.get("failed"):
        sys.exit(f"STOP: {res.get('completed')}/{n} requests completed ({res.get('failed')} failed) in {a.label} "
                 f"{shape} c={conc}; a partial cell is not a rep (raw kept: {rawp})")
    if "generated_texts" in res:
        del res["generated_texts"]
        res["_note"] = "generated_texts dropped at write time; output_lens keeps the counts"
        json.dump(res, open(rawp, "w"))
    busy = [s for s in samples if s[0] > 150]
    energy = sum(s[0] for s in samples)
    out_tok = res.get("total_output_tokens") or 0
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    jpt = round(energy / out_tok, 2) if out_tok else None
    rec = {"label": a.label, "shape": shape, "in": inp if not src else "dataset", "out": outl, "conc": conc,
           "num_prompts": n, "completed": res.get("completed"), "wall_s": round(wall, 1), "started_at": round(t0),
           "out_tps": round(res.get("output_throughput", 0), 2), "goodput_rps": res.get("request_goodput"),
           **{k: round(res[k], 1) for k in res if re.match(r"(median|p50|p99)_(ttft|tpot|itl|e2el)_ms", k)},
           "gpu_j": round(energy) if samples else None, "j_per_out_token": jpt if samples else None,
           "max_temp_c": max((s[2] for s in samples), default=None),
           "throttled_share": round(sum(1 for s in busy if s[1] & 0x60) / len(busy), 2) if busy else None,
           "dataset": src[1] if src else "random", "dataset_sha256": src[2] if src else None, "date_utc": date,
           "rep": next_rep(a.out, a.label, shape, conc, date),
           "engine": a.engine, "spec": a.spec == "on", "config_sha": a.config_sha, "raw": fname,
           "bench_protocol": PROTOCOL, "temperature": 0,
           "cache_state": ctx["cache_state"] if src else None, "salt": tag if src else None,
           "prompt_idx": idx, "assign_seed": ASSIGN_SEED if src else None,
           "skip_chat_template": bool(src and ctx["rendered"]), "warmups": len(prefixes), "warm_s": warm_s,
           "log_requests": logged, "expected_requests": expected, "foreign_requests": foreign,
           "client_path": os.path.basename(a.vllm), "client_version": ctx["client_version"],
           "server_started_at": ctx["server"][0], "model_started_at": ctx["server"][1]}
    accepted = foreign == 0
    if not accepted:  # live traffic shared the GPU: a failed measurement, kept as evidence, never a rep
        rec["rejected"] = "foreign requests during the cell" if foreign else "foreign requests not accountable"
    with open(a.out if accepted else rejected_path(a.out), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{'' if accepted else 'REJECTED '}{a.label:>18} {shape:>5} c={conc} rep {rec['rep']}: {rec['out_tps']:>7} out tok/s | TTFT p50 "
          f"{rec.get('p50_ttft_ms')} p99 {rec.get('p99_ttft_ms')} ms | TPOT p50 {rec.get('p50_tpot_ms')} ms | "
          f"{rec['j_per_out_token']} J/tok | max {rec['max_temp_c']} C | throttled {rec['throttled_share']} | "
          f"warm {len(prefixes)} in {warm_s}s | foreign {foreign}", flush=True)
    return accepted


def self_test():
    ok = True

    def t(name, cond):
        nonlocal ok
        print(f"  {'ok ' if cond else 'FAIL'} {name}")
        ok = ok and bool(cond)

    def stops(fn):
        try:
            fn()
        except SystemExit as e:
            return str(e).startswith("STOP")
        return False

    lens = [(i * 7919) % 97 + 10 for i in range(40)]
    prompts = ["x" * n for n in lens]
    order = sorted(range(40), key=lambda i: (len(prompts[i]), i))
    tercile = {i: (0 if r < 14 else 1 if r < 27 else 2) for r, i in enumerate(order)}
    for n, want in ((3, [1, 1, 1]), (4, [1, 2, 1]), (6, [2, 2, 2]), (8, [3, 3, 2])):
        got = assign(prompts, n)
        t(f"assign n={n} is stratified {want} with no repeats",
          len(set(got)) == n and [sum(tercile[i] == k for i in got) for k in range(3)] == want)
    t("assign is deterministic for (set, n, seed)", assign(prompts, 6) == assign(prompts, 6))
    t("assign depends on the seed", assign(prompts, 6) != assign(prompts, 6, seed=1))
    t("a short tercile spills instead of under-filling", len(set(assign(["a", "bb", "ccc", "dddd"], 4))) == 4)
    t("a cell larger than the set STOPs", stops(lambda: assign(prompts, 41)))

    sysblk = "<|im_start|>system\nYou are an agent.\n# Tools\n{...}<|im_end|>\n"
    p = sysblk + "<|im_start|>user\nfix the bug<|im_end|>\n<|im_start|>assistant\n"
    s1, pre1 = salt_prompt(p, "aa-0", "warm-system", True)
    s2, pre2 = salt_prompt(p, "bb-0", "warm-system", True)
    t("warm-system: the shared prefix is the system block plus the next turn header",
      pre1 == pre2 == sysblk + "<|im_start|>user\n")
    t("warm-system: the salt follows the shared prefix and the rest is unchanged",
      s1 == pre1 + "[bench-salt aa-0]\n" + p[len(pre1):])
    t("two salts diverge right after the shared prefix", os.path.commonprefix([s1, s2]) == pre1 + "[bench-salt ")
    c1, cpre = salt_prompt(p, "aa-0", "cold", True)
    t("cold: the salt opens the system block and nothing is warmed",
      cpre is None and c1.startswith("<|im_start|>system\n[bench-salt aa-0]\nYou are"))
    t("a plain prompt gets a leading salt", salt_prompt("hello", "aa-0", "warm-system", False) == ("[bench-salt aa-0]\nhello", None))
    t("a rendered prompt that opens with a user turn STOPs (the salt would land after it)",
      stops(lambda: salt_prompt("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "aa-0", "warm-system", True)))
    t("a rendered prompt with no turn after the system block STOPs",
      stops(lambda: salt_prompt(sysblk + "trailing text", "aa-0", "warm-system", True)))

    bare = {"HOST_SSH": "", "CONTAINER": "", "BASE_URL": "http://203.0.113.9:8000", "LOG_DONE": "stop processing"}
    t("without BENCH_SSH and BENCH_CONTAINER the server log is not read", not host_logs(bare))
    t("without BENCH_SSH nothing is run remotely", remote(bare, "true") is None)
    t("without host access server facts and request counts are unknown, not guessed",
      server_facts(bare, "m") == (None, None) and finished_requests(bare, "0", "1") is None)
    t("an SSH target alone does not count as a readable log", not host_logs(dict(bare, HOST_SSH="u@h")))

    d = tempfile.mkdtemp()
    try:
        fx = os.path.join(d, "set.jsonl")
        with open(fx, "w") as f:
            f.write(json.dumps({"prompt": "hi"}) + "\n")
        t("a custom set is recorded by file name", natural_source("custom:" + fx)[1] == "custom:set.jsonl")
        t("--dataset-label replaces the recorded name, keeping the file's sha256",
          natural_source("custom:" + fx, "replay:1")[1:] == ("replay:1", natural_source("custom:" + fx)[2]))
        saved = os.environ.pop("BENCH_API_KEY", None)
        try:
            t("without BENCH_API_KEY no key is sent or added",
              "Authorization" not in auth_headers()
              and client_env(None).get("OPENAI_API_KEY") == os.environ.get("OPENAI_API_KEY"))
            os.environ["BENCH_API_KEY"] = "k-test"
            t("BENCH_API_KEY becomes a bearer header and the client's OPENAI_API_KEY",
              auth_headers()["Authorization"] == "Bearer k-test" and client_env(None)["OPENAI_API_KEY"] == "k-test")
        finally:
            os.environ.pop("BENCH_API_KEY", None)
            if saved is not None:
                os.environ["BENCH_API_KEY"] = saved
        path, pre = write_cell([p, p.replace("fix the bug", "add a test")], [0, 1], "cc", "warm-system", True, d)
        sent = [json.loads(x)["prompt"] for x in open(path)]
        t("a cell file salts every request differently and warms the shared prefix once",
          len(pre) == 1 and len({s[len(pre[0]):len(pre[0]) + 20] for s in sent}) == 2)
        t("a cell file is private (0600)", os.stat(path).st_mode & 0o077 == 0)
    finally:
        shutil.rmtree(d)
    print("std-bench self-test " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--label"); ap.add_argument("--tokenizer")
    ap.add_argument("--engine"); ap.add_argument("--spec", choices=["on", "off"])
    ap.add_argument("--config-sha", help="identifies the served config, e.g. a hash of its flags or the commit that holds them")
    ap.add_argument("--dataset", default="random"); ap.add_argument("--base-url")
    ap.add_argument("--dataset-label", help="the name recorded for a custom dataset (default custom:<file name>)")
    ap.add_argument("--conc", default="1,2,3,4"); ap.add_argument("--shapes", default="short,agent")
    ap.add_argument("--reps", type=int, default=1, help="repetitions in this run (quiet check once, at the start)")
    ap.add_argument("--cache-state", default="warm-system", choices=["warm-system", "cold"])
    ap.add_argument("--vllm", default=os.environ.get("VLLM_BENCH") or "vllm",
                    help="the vllm client (with pandas for custom datasets); $VLLM_BENCH overrides the default")
    ap.add_argument("--env-file")
    ap.add_argument("--out", default="rows.jsonl")
    ap.add_argument("--resdir", default="raw")
    ap.add_argument("--cell-dir", default=os.path.join(tempfile.gettempdir(), "std-bench-cells"),
                    help="where a cell's salted prompt subset is written (outside git; deleted after the cell)")
    ap.add_argument("--cell-retries", type=int, default=3,
                    help="re-measure a cell that served foreign requests (the rejected row goes to <out>.rejected.jsonl)")
    ap.add_argument("--quiet-wait-min", type=int, default=60, help="how long to wait for a quiet server (at start and before a retry)")
    ap.add_argument("--dry-run", action="store_true", help="print the vllm commands; contact nothing")
    a = ap.parse_args(argv)
    # the default SIGTERM skips finally, which once leaked a private cell file
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("STOP: terminated"))
    if a.self_test:
        return self_test()
    missing = [k for k in ("model", "label", "tokenizer", "engine", "spec", "config_sha") if not getattr(a, k)]
    if missing:
        ap.error("required: " + ", ".join("--" + k.replace("_", "-") for k in missing))
    hv = bench_env()
    base_url = a.base_url or hv["BASE_URL"]
    if not base_url:
        ap.error("set BENCH_BASE_URL or pass --base-url")
    if re.search(r"[?&]model" + "=", base_url):
        sys.exit("STOP: never send a model query to a router (it loads that model)")
    if a.spec == "on" and a.dataset == "random":
        print("WARNING: a speculative arm on the random dataset; promotion-gate.py will grade it INVALID",
              file=sys.stderr)
    if a.dataset_label and a.dataset == "random":
        ap.error("--dataset-label names a custom dataset; random has its own name")
    src = natural_source(a.dataset, a.dataset_label)
    prompts, rendered = load_prompts(src[0]) if src else (None, False)
    ctx = {"hv": hv, "base_url": base_url, "src": src, "prompts": prompts, "rendered": rendered,
           "cache_state": a.cache_state if rendered else "cold", "env": client_env(a.env_file),
           "client_version": None, "server": None, "cell_dir": a.cell_dir}
    if src and not rendered and a.cache_state == "warm-system":
        print("note: plain prompts have no shared system block; recorded as cache_state cold", file=sys.stderr)
    tmp = None
    if a.dry_run:
        tmp = ctx["cell_dir"] = tempfile.mkdtemp(prefix="std-bench-dry-")
    try:
        if not a.dry_run:
            os.makedirs(a.resdir, exist_ok=True)
            os.makedirs(a.cell_dir, mode=0o700, exist_ok=True)
            ctx["client_version"] = client_preflight(a, ctx["env"], bool(src))
            quiet_or_die(hv, a.quiet_wait_min * 60)
        for _ in range(a.reps):
            for shape in a.shapes.split(","):
                for c in (int(x) for x in a.conc.split(",")):
                    for attempt in range(a.cell_retries + 1):
                        if cell(a, ctx, shape, c):
                            break
                        if attempt == a.cell_retries:
                            sys.exit(f"STOP: {shape} c={c} was contaminated {attempt + 1} times; re-run in a quiet window")
                        wait_quiet(hv, a.quiet_wait_min * 60)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    if not a.dry_run:
        print(f"rows: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
