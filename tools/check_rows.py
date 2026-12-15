#!/usr/bin/env python3
"""Check serving-benchmark rows (JSON Lines) against schema/serving-bench-row.schema.json.

usage: check_rows.py ROWS.jsonl [ROWS.jsonl ...]
       check_rows.py --all          every results/*/rows*.jsonl in this repository
       check_rows.py --self-test

A row fails when it misses a required field, has a field of the wrong type or out of range, or carries
a value that looks like a private location: an absolute home-directory path or a private IPv4 address.
Write those as placeholders such as ${AGX_HOST} or ${MODEL_DIR}.

Standard library only. It understands the parts of JSON Schema the row schema uses: type (one or a
list), required, minimum, maximum, minLength, enum, pattern and array items.
Exit 0 = every row passes, 1 = at least one fails, 2 = usage error.
"""
import glob
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA = os.path.join(ROOT, "schema", "serving-bench-row.schema.json")
TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}
PRIVATE = [
    (re.compile(r"(^|[\s\"'=:(])(/home/|/Users/|/root/|~/)"), "a home-directory path"),
    (re.compile(r"\b(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"), "a private IPv4 address"),
]


def check_value(name, value, spec):
    errors = []
    kinds = spec.get("type")
    if kinds is not None:
        kinds = kinds if isinstance(kinds, list) else [kinds]
        if not any(TYPES[k](value) for k in kinds):
            return [f"{name}: expected {' or '.join(kinds)}, got {type(value).__name__}"]
    if value is None:
        return errors
    if "enum" in spec and value not in spec["enum"]:
        errors.append(f"{name}: {value!r} is not one of {spec['enum']}")
    if TYPES["number"](value):
        if "minimum" in spec and value < spec["minimum"]:
            errors.append(f"{name}: {value} is below {spec['minimum']}")
        if "maximum" in spec and value > spec["maximum"]:
            errors.append(f"{name}: {value} is above {spec['maximum']}")
    if isinstance(value, str):
        if len(value) < spec.get("minLength", 0):
            errors.append(f"{name}: empty")
        if "pattern" in spec and not re.search(spec["pattern"], value):
            errors.append(f"{name}: {value!r} does not match {spec['pattern']}")
    if isinstance(value, list) and "items" in spec:
        for i, item in enumerate(value):
            errors += check_value(f"{name}[{i}]", item, spec["items"])
    return errors


def private_values(name, value):
    if isinstance(value, str):
        return [f"{name}: holds {what}; write a placeholder instead" for rx, what in PRIVATE if rx.search(value)]
    if isinstance(value, list):
        return [e for i, v in enumerate(value) for e in private_values(f"{name}[{i}]", v)]
    if isinstance(value, dict):
        return [e for k, v in value.items() for e in private_values(f"{name}.{k}", v)]
    return []


def check_row(row, schema):
    if not isinstance(row, dict):
        return ["not a JSON object"]
    errors = [f"{k}: missing" for k in schema["required"] if k not in row]
    for k, v in row.items():
        if k in schema["properties"]:
            errors += check_value(k, v, schema["properties"][k])
        errors += private_values(k, v)
    return errors


def check_file(path, schema):
    failures = 0
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"{path}:{n}: not JSON ({e.msg})")
                failures += 1
                continue
            errors = check_row(row, schema)
            for e in errors:
                print(f"{path}:{n}: {e}")
            failures += bool(errors)
    return failures


def load_schema():
    with open(SCHEMA, encoding="utf-8") as f:
        return json.load(f)


def self_test():
    schema = load_schema()
    good = {"label": "a", "shape": "short", "conc": 1, "out_tps": 10.5, "engine": "vllm-0.20", "spec": False,
            "config_sha": "abc", "dataset": "random", "date_utc": "2026-12-14", "rep": 1, "bench_protocol": 2,
            "prompt_idx": [0, 3], "cache_state": None, "client_path": "vllm"}
    cases = [
        ("good row passes", good, 0),
        ("missing field fails", {k: v for k, v in good.items() if k != "engine"}, 1),
        ("wrong type fails", dict(good, conc="3"), 1),
        ("bool is not an integer", dict(good, rep=True), 1),
        ("below minimum fails", dict(good, conc=0), 1),
        ("bad date fails", dict(good, date_utc="12/14/2026"), 1),
        ("bad enum fails", dict(good, cache_state="hot"), 1),
        ("bad array item fails", dict(good, prompt_idx=[0, -1]), 1),
        # Built at run time, so the file itself holds no home path or private address.
        ("home path fails", dict(good, client_path="/" + "home" + "/someone/venv/bin/vllm"), 1),
        ("tilde path fails", dict(good, raw="~/bench/raw.json"), 1),
        ("private address fails", dict(good, base_url="http://" + ".".join(["192", "168", "0", "7"]) + ":8000"), 1),
        ("public address passes", dict(good, base_url="http://203.0.113.9:8000"), 0),
        ("extra field passes", dict(good, note="anything"), 0),
    ]
    failed = 0
    for name, row, want in cases:
        got = int(bool(check_row(row, schema)))
        ok = got == want
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rows.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write(json.dumps(good) + "\n\nnot json\n" + json.dumps(dict(good, rep=0)) + "\n")
        got = check_file(p, schema)
        ok = got == 2
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} a file counts its bad lines (got {got}, want 2)")
    print("self-test:", "FAIL" if failed else "ok")
    return 1 if failed else 0


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    if argv == ["--all"]:
        argv = sorted(glob.glob(os.path.join(ROOT, "results", "*", "rows*.jsonl")))
        if not argv:
            print("no results/*/rows*.jsonl yet; nothing to check")
            return 0
    if not argv or any(a.startswith("-") for a in argv):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    schema = load_schema()
    failures = sum(check_file(p, schema) for p in argv)
    print(f"{failures} row(s) fail" if failures else f"all rows pass ({len(argv)} file(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
