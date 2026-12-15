#!/usr/bin/env python3
"""Quality guard for engine/quant swaps: the first 50 GSM8K test problems, exact numeric match.

usage: quality-gsm8k50.py --model NAME --label LABEL [--engine E --spec on|off --config-sha SHA]
                          [--base-url URL] [--set bench/data/gsm8k50.json] [--out quality.jsonl]
       quality-gsm8k50.py --self-test
- The server's OpenAI-compatible base URL comes from --base-url or BENCH_BASE_URL; BENCH_API_KEY, when set, is sent
  as a bearer key.
- Frozen set: bench/data/gsm8k50.json (MIT, see bench/data/GSM8K-LICENSE; tracked; its sha256 is stored inside and re-checked on every run; a changed
  hash refuses to run).
- Thinking OFF (chat_template_kwargs.enable_thinking=false), temperature 0, max_tokens 1024, 3 concurrent requests.
  This is a coarse regression guard (did the quant get dumber?), NOT a leaderboard score. With n=50 a difference of
  <= 3 problems is noise; promotion-gate.py holds at more than --quality-margin (default 1) worse, which is
  deliberately stricter than noise: a HOLD costs a re-run, a missed regression costs a bad deploy.
Appends a row with date_utc, rep and the arm fingerprint to the output file.
"""
import argparse, concurrent.futures as cf, datetime, hashlib, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(HERE, "data", "gsm8k50.json")


def load_set(path):
    d = json.load(open(path))
    if hashlib.sha256(json.dumps(d["items"], sort_keys=True).encode()).hexdigest() != d["sha256"]:
        raise SystemExit(f"STOP: {path} hash mismatch")
    return d


def ask(base, model, q):
    body = {"model": model, "temperature": 0, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": q + "\n\nSolve step by step, then end with a final line 'Answer: <number>'."}]}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return d["choices"][0]["message"].get("content") or "", d["usage"]["completion_tokens"]


def num(s):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", s) or re.findall(r"(-?[\d,]*\.?\d+)", s)
    return m[-1].replace(",", "").rstrip(".") if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model"); ap.add_argument("--label")
    ap.add_argument("--engine"); ap.add_argument("--spec", choices=["on", "off"]); ap.add_argument("--config-sha")
    ap.add_argument("--base-url")
    ap.add_argument("--set", default=SET)
    ap.add_argument("--out", default="quality.jsonl")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.model and a.label):
        ap.error("required: --model, --label")
    base = a.base_url or os.environ.get("BENCH_BASE_URL")
    if not base:
        ap.error("set BENCH_BASE_URL or pass --base-url")
    if re.search(r"[?&]model" + "=", base):
        sys.exit("STOP: never send a model query to a router (it loads that model)")
    d = load_set(a.set); t0 = time.time()
    with cf.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda it: ask(base, a.model, it["q"]), d["items"]))

    def ok(txt, gold):
        try:
            return float(num(txt)) == float(gold)
        except (TypeError, ValueError):
            return False
    correct = [ok(txt, it["a"]) for (txt, _), it in zip(res, d["items"])]
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    rep = 1 + sum(1 for line in (open(a.out) if os.path.exists(a.out) else [])
                  if (json.loads(line).get("label"), json.loads(line).get("date_utc")) == (a.label, date))
    mct = round(sum(t for _, t in res) / len(res))
    rec = {"label": a.label, "set": "gsm8k-test-first50", "set_sha256": d["sha256"], "correct": sum(correct),
           "n": len(correct), "mean_completion_tokens": mct,
           "wall_s": round(time.time() - t0), "wrong_idx": [i for i, c in enumerate(correct) if not c],
           "date_utc": date, "rep": rep, "engine": a.engine, "spec": None if a.spec is None else a.spec == "on",
           "config_sha": a.config_sha}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{a.label}: {rec['correct']}/{rec['n']} correct, mean {rec['mean_completion_tokens']} tokens, "
          f"{rec['wall_s']} s; wrong: {rec['wrong_idx']}")
    return 0


def self_test():
    ok = True

    def t(name, cond):
        nonlocal ok
        print(f"  {'ok ' if cond else 'FAIL'} {name}")
        ok = ok and bool(cond)
    d = load_set(SET)
    t("the frozen set loads and its hash matches", len(d["items"]) == 50)
    t("the final 'Answer:' line wins", num("2 + 3 = 5 ... Answer: 18") == "18")
    t("thousands separators and a dollar sign are read", num("Answer: $1,234") == "1234")
    t("without an Answer line the last number is used", num("so she makes 18 dollars.") == "18")
    t("no number at all is None", num("I cannot tell") is None)
    bad = dict(d, items=d["items"][:-1])
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(bad, f)
    try:
        load_set(f.name)
        t("a changed set refuses to load", False)
    except SystemExit as e:
        t("a changed set refuses to load", str(e).startswith("STOP"))
    finally:
        os.remove(f.name)
    print("quality-gsm8k50 self-test " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
