#!/usr/bin/env python3
"""Promotion gate: grade a CANDIDATE serving arm against a BASELINE arm from bench rows. Offline; never contacts a host.

usage: promotion-gate.py --rows ROWS.jsonl [--rows ...] --baseline LABEL --candidate LABEL
                         [--quality Q.jsonl] [--arms ARMS.json] [--metric out_tps] [--target SHAPE:CONC,...]
                         [--band-min 0.05] [--quality-margin 1] [--raw-dir DIR]
       promotion-gate.py --self-test

Rows are what std-bench.py writes (label, shape, conc, the metric, j_per_out_token, dataset, date_utc,
rep, engine, spec, config_sha). Rows that predate those fields take them from --arms (label -> fields); a missing
date is read from the row's raw vllm result in --raw-dir when present.

Verdict (exit 0 / 1 / 2):
  INVALID  the comparison cannot be graded: < 3 reps per arm per cell; both arms carry one fingerprint (engine, spec,
           config_sha), so the change was never applied; a speculative arm was benched on the random dataset or an
           unrecorded one (random prompts distort speculative decoding in either direction); a non-speculative arm
           claims more than 100% memory-bandwidth utilisation (weights_gb x per-stream tok/s > peak_gbs); a cell has
           duplicate reps (a copied row is not a repetition); the arms ran on different datasets. Fingerprints are
           compared case- and whitespace-normalised. A skipped roof check is printed as a note, never silent.
           Natural-text arms must follow bench protocol 2 (std-bench.py): a row predating it (no per-request cache
           salt or recorded cache state) may have been served from an earlier rep's prompt cache (2026-09-29: TTFT
           13.8 s -> 1.0 s between reps); the arms ran in different cache states; a salt repeats (a rep was not
           independent); the arms sent different prompt subsets for a shared cell; a cell served foreign requests or
           was never checked for them; not every request in a cell completed; the natural-text rows differ in
           sampling temperature or prompt rendering. The protocol fields are read from the rows only, never from --arms.
  HOLD     gradable but not a win: a target cell's candidate median does not beat the baseline median by more than
           the noise band = max(--band-min, relative range of the baseline reps); a non-target cell regresses by
           more than its band; J per output token (the paired cost metric) rises by more than its band; the quality
           guard is missing or the candidate is more than --quality-margin problems worse on the same set sha; every
           candidate rep of a cell falls on one UTC date, or, when rows record started_at, a cell's candidate reps
           span less than 8 h (two dates across midnight are not a fresh day). Checked per shared cell.
  PROMOTE  no INVALID or HOLD reason. The gate only grades; it never edits configs or deploys.
The grader is never the optimizer: the loop that proposes a change cannot edit this file (it is reviewed like code).
"""
import argparse, json, os, statistics, sys

LOWER_IS_BETTER_SUFFIXES = ("_ms", "j_per_out_token")


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def fill(rows, arms, raw_dir):
    """Rows that predate the recorded fields take them from the arms file; a missing date comes from the raw result."""
    out = []
    for r in rows:
        r = dict(r)
        for k, v in (arms.get(r.get("label")) or {}).items():
            if k not in PROTOCOL_FIELDS:  # a sidecar file cannot vouch for how a rep was measured
                r.setdefault(k, v)
        if not r.get("date_utc") and raw_dir and r.get("raw"):
            p = os.path.join(raw_dir, r["raw"])
            if os.path.exists(p):
                d = json.load(open(p)).get("date", "")  # vllm writes the bench host's LOCAL clock here
                if len(d) >= 8:
                    r["date_local"] = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        out.append(r)
    return out


def rel_range(vals):
    """Relative spread of repeated runs: (max - min) / median."""
    m = statistics.median(vals)
    return (max(vals) - min(vals)) / m if m else 0.0


def norm(v):
    return v.strip().lower() if isinstance(v, str) else v


def fingerprint(r):
    """(engine, spec, config_sha), case- and whitespace-normalised: 'Llama.CPP ' is the same engine as 'llama.cpp'."""
    return (norm(r.get("engine")), r.get("spec"), norm(r.get("config_sha")))


BOOKKEEPING = {"rep", "date_utc", "date_local", "date_source", "_note", "raw", "salt", "server_started_at",
               "model_started_at", "started_at"}
FRESH_DAY_HOURS = 8
PROTOCOL_FIELDS = {"started_at", "completed", "num_prompts", "temperature", "skip_chat_template", "bench_protocol", "salt", "cache_state", "prompt_idx", "foreign_requests"}


def duplicate_reps(rs):
    """Rows that are not independent repetitions. Any ONE shared key makes two rows the same run: the same date + rep
    index, the same raw result file, or an identical measurement (every field except rep/date bookkeeping; real runs
    never repeat every timing to the last digit). A relabelled copy or a reused raw file is caught, not just an exact
    duplicate row."""
    seen, dups = {}, 0
    for i, r in enumerate(rs):
        keys = [("measurement", json.dumps({k: v for k, v in r.items() if k not in BOOKKEEPING}, sort_keys=True))]
        if r.get("raw"):
            keys.append(("raw", r["raw"]))
        if r.get("rep") is not None and run_date(r):
            keys.append(("rep", run_date(r), r["rep"]))
        if any(k in seen for k in keys):
            dups += 1
        for k in keys:
            seen.setdefault(k, i)
    return dups


def protocol2(r):
    """A natural-text row carries every bench-protocol-2 field the checks below grade, with the right type."""
    num = lambda v: type(v) in (int, float)
    return (type(r.get("bench_protocol")) is int and r["bench_protocol"] >= 2 and bool(r.get("cache_state"))
            and bool(r.get("salt")) and type(r.get("num_prompts")) is int and type(r.get("completed")) is int
            and isinstance(r.get("prompt_idx"), list) and len(r["prompt_idx"]) == r["num_prompts"]
            and num(r.get("temperature")) and type(r.get("skip_chat_template")) is bool)


def fresh_day(rs):
    """None if the reps are a fresh-day re-measure, else the reason they are not. Two UTC dates alone can be minutes
    apart across midnight, so rows that record started_at must also span FRESH_DAY_HOURS; once any row records it,
    every row must."""
    dates = {run_date(r) for r in rs}
    if None in dates or "" in dates:
        return "rows without a recorded date: cannot confirm a fresh day re-measure"
    if len(dates) < 2:
        return f"every rep is from {dates.pop()}: re-measure on a fresh day"
    if any("started_at" in r for r in rs):
        starts = [r.get("started_at") for r in rs]
        if not all(type(t) in (int, float) for t in starts):
            return "some reps record no numeric started_at: cannot confirm a fresh day re-measure"
        span_h = (max(starts) - min(starts)) / 3600
        if span_h < FRESH_DAY_HOURS:
            return f"reps span {span_h:.1f} h (< {FRESH_DAY_HOURS} h): re-measure on a fresh day"
    return None


def run_date(r):
    return r.get("date_utc") or r.get("date_local")


def evaluate(rows, quality, base, cand, metric="out_tps", targets=None, band_min=0.05, quality_margin=1):
    """Return (verdict, reasons, cell_lines). reasons = [(level, text)]; any INVALID beats any HOLD."""
    reasons, lines = [], []
    lower = metric.endswith(LOWER_IS_BETTER_SUFFIXES)
    arm = {lab: [r for r in rows if r.get("label") == lab] for lab in (base, cand)}
    for lab, rs in arm.items():
        if not rs:
            reasons.append(("INVALID", f"no rows for arm {lab!r}"))
    if any(level == "INVALID" for level, _ in reasons):
        return "INVALID", reasons, lines

    # Arm-level checks: was the change applied, and is the workload valid for a speculative engine?
    fps = {lab: {fingerprint(r) for r in rs} for lab, rs in arm.items()}
    for lab, fp in fps.items():
        if any(None in f for f in fp):
            reasons.append(("INVALID", f"arm {lab!r} has rows with no recorded fingerprint (engine, spec, config_sha)"))
    if fps[base] & fps[cand]:
        reasons.append(("INVALID", "both arms share a fingerprint (engine, spec, config_sha): the change was never applied"))
    for lab, rs in arm.items():
        spec_rows = [r for r in rs if r.get("spec")]
        if any(not r.get("dataset") for r in spec_rows):
            reasons.append(("INVALID", f"speculative arm {lab!r} has rows with no recorded dataset"))
        if any(str(r.get("dataset", "")).startswith("random") for r in spec_rows):
            reasons.append(("INVALID", f"speculative arm {lab!r} was benched on the random dataset; random prompts distort "
                                       "draft acceptance (compare on natural text or a replay set)"))

    # Bench protocol 2: natural-text reps must be independent of each other and of the other arm (see the docstring).
    natural = {lab: [r for r in rs if not str(r.get("dataset", "")).startswith("random")] for lab, rs in arm.items()}
    for lab, rs in natural.items():
        old = [r for r in rs if not protocol2(r)]
        if old:
            reasons.append(("INVALID", f"arm {lab!r}: {len(old)} natural-text row(s) predate bench protocol 2 (no "
                                       "per-request cache salt, cache state or prompt subset): reps may have been served from "
                                       "an earlier rep's prompt cache"))
        foreign = [r for r in rs if type(r.get("foreign_requests")) is not int or r["foreign_requests"] != 0]
        if foreign and not old:
            reasons.append(("INVALID", f"arm {lab!r}: {len(foreign)} row(s) served foreign requests during the cell or "
                                       "were never checked for them (foreign_requests must be 0)"))
        partial = [r for r in rs if r.get("completed") != r.get("num_prompts")]
        if partial and not old:
            reasons.append(("INVALID", f"arm {lab!r}: {len(partial)} row(s) where not every request completed "
                                       "(completed != num_prompts): a partial cell is not a rep"))
    for field, what in (("cache_state", "cache states"), ("temperature", "sampling temperatures"),
                        ("skip_chat_template", "prompt renderings (skip_chat_template)")):
        vals = {json.dumps(r.get(field)) for rs in natural.values() for r in rs}
        if len(vals) > 1:
            reasons.append(("INVALID", f"the natural-text rows ran in different {what} ({', '.join(sorted(vals))})"))
    salts = [r["salt"] for rs in natural.values() for r in rs if r.get("salt")]
    if len(salts) != len(set(salts)):
        reasons.append(("INVALID", f"{len(salts) - len(set(salts))} repeated cache salt(s): a salted rep was re-sent or "
                                   "copied, so it is not an independent repetition"))

    datasets = {(r.get("dataset"), r.get("dataset_sha256")) for rs in arm.values() for r in rs}
    if len(datasets) > 1:
        reasons.append(("INVALID", "the arms were benched on different datasets "
                                   f"({', '.join(sorted(str(d[0]) for d in datasets))}): not a like-for-like comparison; "
                                   "re-bench the baseline on the candidate's dataset"))
    for lab, rs in arm.items():
        if all(not (r.get("weights_gb") and r.get("peak_gbs")) for r in rs if not r.get("spec")) \
                and any(not r.get("spec") for r in rs):
            lines.append(f"note: bandwidth-roof check skipped for non-speculative arm {lab!r} "
                         "(weights_gb / peak_gbs not declared)")
        elif all(r.get("spec") for r in rs):
            lines.append(f"note: bandwidth-roof check skipped for arm {lab!r} (speculative: the plain roof does not apply)")
    if any(not r.get("date_utc") and r.get("date_local") for r in arm[cand]):
        lines.append("note: candidate dates come from local-clock raw timestamps, not UTC; a run near midnight may "
                     "count as the wrong day")

    cells = sorted({(r["shape"], r["conc"]) for r in arm[base]} & {(r["shape"], r["conc"]) for r in arm[cand]})
    if not cells:
        reasons.append(("INVALID", "the arms share no (shape, conc) cell"))
        return "INVALID", reasons, lines
    targets = set(cells) if targets is None else set(targets)
    missing = targets - set(cells)
    if missing:
        reasons.append(("INVALID", f"target cells not benched on both arms: {sorted(missing)}"))

    for cell in cells:
        b = [r for r in arm[base] if (r["shape"], r["conc"]) == cell]
        c = [r for r in arm[cand] if (r["shape"], r["conc"]) == cell]
        tag = f"{cell[0]} c={cell[1]}"
        dup = False
        for lab, rs in ((base, b), (cand, c)):
            n_dup = duplicate_reps(rs)
            if n_dup:
                reasons.append(("INVALID", f"{tag}: arm {lab!r} has {n_dup} duplicate rep(s) (same date + rep index, raw "
                                           "file or measurement): a copied or relabelled row is not a repetition"))
                dup = True
        if dup:
            continue
        subsets = {json.dumps(r.get("prompt_idx")) for r in b + c if not str(r.get("dataset", "")).startswith("random")}
        if len(subsets) > 1:
            reasons.append(("INVALID", f"{tag}: the reps did not all send the same prompt subset (prompt_idx differs): "
                                       "not a like-for-like comparison"))
            continue
        if len(b) < 3 or len(c) < 3:
            reasons.append(("INVALID", f"{tag}: {len(b)} baseline / {len(c)} candidate reps; at least 3 each are needed"))
            continue
        # physics floor: a non-speculative stream cannot read the weights faster than the memory bus
        for lab, rs in ((base, b), (cand, c)):
            for r in rs:
                if not r.get("spec") and r.get("weights_gb") and r.get("peak_gbs") and r.get("out_tps"):
                    mbu = r["out_tps"] / r["conc"] * r["weights_gb"] / r["peak_gbs"]
                    if mbu > 1.0:
                        reasons.append(("INVALID", f"{tag}: non-speculative arm {lab!r} implies {mbu:.0%} memory-bandwidth "
                                                   "utilisation (above the roof: a measurement bug)"))
                        break
        bv, cv = [r[metric] for r in b if r.get(metric) is not None], [r[metric] for r in c if r.get(metric) is not None]
        if len(bv) < 3 or len(cv) < 3:
            reasons.append(("INVALID", f"{tag}: metric {metric!r} missing from rows"))
            continue
        bm, cm = statistics.median(bv), statistics.median(cv)
        band = max(band_min, rel_range(bv))
        gain = (bm - cm) / bm if lower else (cm - bm) / bm
        lines.append(f"{tag}: baseline {bm:.4g} (n={len(bv)}, range {rel_range(bv):.1%}) -> candidate {cm:.4g} "
                     f"(n={len(cv)}, range {rel_range(cv):.1%}): {gain:+.1%} vs band {band:.1%}"
                     + (" [target]" if cell in targets else ""))
        if cell in targets and gain <= band:
            reasons.append(("HOLD", f"{tag}: {gain:+.1%} on {metric} is inside the noise band ({band:.1%})"))
        if cell not in targets and gain < -band:
            reasons.append(("HOLD", f"{tag}: non-target cell regresses {gain:+.1%} on {metric} (band {band:.1%})"))
        bj = [r["j_per_out_token"] for r in b if r.get("j_per_out_token") is not None]
        cj = [r["j_per_out_token"] for r in c if r.get("j_per_out_token") is not None]
        if len(bj) >= 3 and len(cj) >= 3:
            jb, jc = statistics.median(bj), statistics.median(cj)
            jband = max(band_min, rel_range(bj))
            if (jc - jb) / jb > jband:
                reasons.append(("HOLD", f"{tag}: J per output token rises {jb:.3g} -> {jc:.3g} (band {jband:.1%})"))

    # fresh day per shared cell: an arm-wide check let one cell's reps sit minutes apart while another's moved
    stale = {}
    for cell in cells:
        why = fresh_day([r for r in arm[cand] if (r["shape"], r["conc"]) == cell])
        if why:
            stale.setdefault(why.split(":")[0] if why.startswith("reps span") else why, []).append(f"{cell[0]} c={cell[1]}")
    for why, where in stale.items():
        reasons.append(("HOLD", f"candidate cells {', '.join(where)}: {why}"))

    if not quality:
        reasons.append(("HOLD", "quality guard not run (no quality rows)"))
    else:
        qb = [q for q in quality if q.get("label") == base]
        qc = [q for q in quality if q.get("label") == cand]
        shared = {q.get("set_sha256") for q in qb} & {q.get("set_sha256") for q in qc}
        if not shared:
            reasons.append(("HOLD", "quality guard missing for an arm, or run on different set shas"))
        else:
            sha = sorted(shared)[0]
            qbm = statistics.median(q["correct"] for q in qb if q.get("set_sha256") == sha)
            qcm = statistics.median(q["correct"] for q in qc if q.get("set_sha256") == sha)
            lines.append(f"quality ({sha[:12]}): baseline {qbm} -> candidate {qcm} correct (margin {quality_margin})")
            if qcm < qbm - quality_margin:
                reasons.append(("HOLD", f"quality drops {qbm} -> {qcm} correct, beyond the margin of {quality_margin}"))

    if any(level == "INVALID" for level, _ in reasons):
        return "INVALID", reasons, lines
    if reasons:
        return "HOLD", reasons, lines
    return "PROMOTE", reasons, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", action="append", default=[])
    ap.add_argument("--baseline"); ap.add_argument("--candidate")
    ap.add_argument("--quality", action="append", default=[])
    ap.add_argument("--arms"); ap.add_argument("--raw-dir")
    ap.add_argument("--metric", default="out_tps")
    ap.add_argument("--target", help="comma list of shape:conc cells the change targets (default: every shared cell)")
    ap.add_argument("--band-min", type=float, default=0.05)
    ap.add_argument("--quality-margin", type=int, default=1)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.rows and a.baseline and a.candidate):
        ap.error("--rows, --baseline and --candidate are required")
    arms = json.load(open(a.arms)) if a.arms else {}
    rows = fill(load_rows(a.rows), arms, a.raw_dir)
    quality = load_rows(a.quality) if a.quality else None
    targets = {tuple(x.split(":")) for x in a.target.split(",")} if a.target else None
    targets = {(s, int(c)) for s, c in targets} if targets else None
    verdict, reasons, lines = evaluate(rows, quality, a.baseline, a.candidate, a.metric, targets, a.band_min,
                                       a.quality_margin)
    print(f"promotion-gate: {a.candidate} vs {a.baseline} on {a.metric}")
    for line in lines:
        print("  " + line)
    for level, text in reasons:
        print(f"  {level}: {text}")
    print(f"verdict: {verdict}")
    return {"PROMOTE": 0, "HOLD": 1, "INVALID": 2}[verdict]


def self_test():
    here = os.path.dirname(os.path.abspath(__file__))
    fx = os.path.join(here, "fixtures", "promotion-gate")
    base_rows = load_rows([os.path.join(fx, "rows.jsonl")])
    base_q = load_rows([os.path.join(fx, "quality.jsonl")])
    ok = True

    def case(name, want, rows=None, quality="default", want_text=None, want_line=None, **kw):
        nonlocal ok
        q = base_q if quality == "default" else quality
        verdict, reasons, lines = evaluate(rows if rows is not None else base_rows, q, "base", "cand", **kw)
        hit = verdict == want and (want_text is None or any(want_text in t for _, t in reasons)) \
            and (want_line is None or any(want_line in line for line in lines))
        print(f"  {'ok ' if hit else 'FAIL'} {name} (got {verdict}{'; ' + '; '.join(t for _, t in reasons) if not hit else ''})")
        ok = ok and hit

    def mut(fn):
        """Copy of the fixture rows with fn applied to each (fn mutates its row in place)."""
        out = []
        for r in base_rows:
            r = dict(r); fn(r); out.append(r)
        return out

    case("a clean win with a fresh-day re-measure promotes", "PROMOTE", targets={("agent", 3)})
    case("fewer than 3 reps is INVALID", "INVALID", rows=[r for r in base_rows if not (r["label"] == "cand" and r["rep"] == 3)],
         targets={("agent", 3)}, want_text="reps")
    case("one fingerprint on both arms (change never applied) is INVALID", "INVALID",
         rows=mut(lambda r: r.update(config_sha="aaaa1111")), targets={("agent", 3)}, want_text="fingerprint")
    case("a speculative arm on the random dataset is INVALID", "INVALID",
         rows=mut(lambda r: r.update(dataset="random")), targets={("agent", 3)}, want_text="random")
    case("a speculative arm with no recorded dataset is INVALID", "INVALID",
         rows=mut(lambda r: r.pop("dataset")), targets={("agent", 3)}, want_text="dataset")
    case("a non-speculative arm above the bandwidth roof is INVALID", "INVALID",
         rows=mut(lambda r: r.update(spec=False, weights_gb=20.0, peak_gbs=1008) if r["label"] == "cand" else r.update(spec=False)),
         targets={("agent", 3)}, want_text="bandwidth")
    case("a gain inside the noise band holds", "HOLD",
         rows=mut(lambda r: r.update(out_tps=r["out_tps"] * (1.02 / 1.2)) if r["label"] == "cand" and r["conc"] == 3 else None),
         targets={("agent", 3)}, want_text="noise band")
    case("a regression on a non-target cell holds", "HOLD",
         rows=mut(lambda r: r.update(out_tps=r["out_tps"] * 0.8) if r["label"] == "cand" and r["conc"] == 1 else None),
         targets={("agent", 3)}, want_text="regress")
    case("higher J per token (the paired cost) holds", "HOLD",
         rows=mut(lambda r: r.update(j_per_out_token=12.0) if r["label"] == "cand" else None),
         targets={("agent", 3)}, want_text="J per")
    case("a quality drop beyond the margin holds", "HOLD",
         quality=[dict(q, correct=45) if q["label"] == "cand" else q for q in base_q], targets={("agent", 3)},
         want_text="quality")
    case("a missing quality guard holds", "HOLD", quality=None, targets={("agent", 3)}, want_text="quality")
    case("all candidate reps on one date hold (fresh-day re-measure)", "HOLD",
         rows=mut(lambda r: r.update(date_utc="2026-10-01")), targets={("agent", 3)}, want_text="fresh day")
    case("latency metrics are lower-is-better", "PROMOTE",
         rows=mut(lambda r: r.update(p50_tpot_ms=10.0 if r["label"] == "cand" else 20.0)),
         metric="p50_tpot_ms", targets={("agent", 3)})

    # review findings on inv-promotion-gate (2026-09-28): each was a wrong or silent verdict
    dup = [r for r in base_rows if not (r["label"] == "cand" and r["rep"] == 3)]
    dup += [dict(r) for r in base_rows if r["label"] == "cand" and r["rep"] == 2]
    case("a duplicated row does not count as a rep", "INVALID", rows=dup, targets={("agent", 3)}, want_text="duplicate")
    case("engine case and whitespace do not make a new fingerprint", "INVALID",
         rows=mut(lambda r: r.update(config_sha="aaaa1111", engine=" Llama.CPP ") if r["label"] == "cand" else None),
         targets={("agent", 3)}, want_text="fingerprint")
    edited = [r for r in base_rows if not (r["label"] == "cand" and r["rep"] == 3)]
    edited += [dict(r, rep=3) for r in base_rows if r["label"] == "cand" and r["rep"] == 1]
    case("a copied row with an edited rep index is a duplicate", "INVALID", rows=edited, targets={("agent", 3)},
         want_text="duplicate")
    case("one raw result file under several reps is a duplicate", "INVALID",
         rows=mut(lambda r: r.update(raw="same.json") if r["label"] == "cand" else None), targets={("agent", 3)},
         want_text="duplicate")
    case("arms benched on different datasets are INVALID", "INVALID",
         rows=mut(lambda r: r.update(dataset="custom:other-set") if r["label"] == "cand" else None),
         targets={("agent", 3)}, want_text="different datasets")
    case("a skipped bandwidth-roof check is reported", "PROMOTE", targets={("agent", 3)}, want_line="roof check skipped")
    case("a local-clock date is labelled, not passed off as UTC", "PROMOTE",
         rows=mut(lambda r: r.update(date_local=r.pop("date_utc"))), targets={("agent", 3)}, want_line="local-clock")

    # bench protocol 2 (card inv-replay-bench-cache-isolation, 2026-09-29): natural-text reps must be independent
    proto = lambda r: [r.pop(k, None) for k in ("bench_protocol", "salt", "cache_state")]
    case("natural-text rows that predate bench protocol 2 are INVALID", "INVALID",
         rows=mut(lambda r: proto(r) if r["label"] == "base" else None), targets={("agent", 3)}, want_text="protocol 2")
    case("the protocol fields cannot come from the --arms sidecar", "INVALID",
         rows=fill(mut(proto), {"base": {"bench_protocol": 2, "salt": "s", "cache_state": "warm-system"},
                                "cand": {"bench_protocol": 2, "salt": "t", "cache_state": "warm-system"}}, None),
         targets={("agent", 3)}, want_text="protocol 2")
    case("arms in different cache states are INVALID", "INVALID",
         rows=mut(lambda r: r.update(cache_state="cold") if r["label"] == "cand" else None), targets={("agent", 3)},
         want_text="cache states")
    case("a repeated salt (a re-sent or copied rep) is INVALID", "INVALID",
         rows=mut(lambda r: r.update(salt="salt-00") if r["label"] == "cand" and r["rep"] == 2 else None),
         targets={("agent", 3)}, want_text="salt")
    case("a salt shared across the arms is INVALID", "INVALID",
         rows=mut(lambda r: r.update(salt="shared-" + str(r["conc"]) + str(r["rep"]))), targets={("agent", 3)},
         want_text="salt")
    case("different prompt subsets for a shared cell are INVALID", "INVALID",
         rows=mut(lambda r: r.update(prompt_idx=[1, 2, 3]) if r["label"] == "cand" and r["conc"] == 1 else None),
         targets={("agent", 3)}, want_text="prompt subset")
    case("foreign requests during a cell are INVALID", "INVALID",
         rows=mut(lambda r: r.update(foreign_requests=2) if r["label"] == "cand" and r["rep"] == 1 else None),
         targets={("agent", 3)}, want_text="foreign")
    case("an unchecked foreign-request count is INVALID", "INVALID",
         rows=mut(lambda r: r.update(foreign_requests=None) if r["label"] == "base" and r["rep"] == 3 else None),
         targets={("agent", 3)}, want_text="foreign")
    case("a row with no prompt subset is pre-protocol (review round 1)", "INVALID",
         rows=mut(lambda r: r.pop("prompt_idx")), targets={("agent", 3)}, want_text="protocol 2")
    case("foreign_requests False is not a checked 0", "INVALID",
         rows=mut(lambda r: r.update(foreign_requests=False) if r["label"] == "cand" else None), targets={("agent", 3)},
         want_text="foreign")
    case("a partial cell is not a rep", "INVALID",
         rows=mut(lambda r: r.update(completed=2) if r["label"] == "cand" and r["rep"] == 1 else None),
         targets={("agent", 3)}, want_text="partial")
    case("arms at different temperatures are INVALID", "INVALID",
         rows=mut(lambda r: r.update(temperature=0.7) if r["label"] == "cand" else None), targets={("agent", 3)},
         want_text="temperatures")
    case("arms with different prompt renderings are INVALID", "INVALID",
         rows=mut(lambda r: r.update(skip_chat_template=False) if r["label"] == "cand" else None), targets={("agent", 3)},
         want_text="renderings")
    case("candidate reps across UTC midnight but minutes apart hold", "HOLD",
         rows=mut(lambda r: r.update(started_at=1790726000 + 60 * r["rep"]) if r["label"] == "cand" else None),
         targets={("agent", 3)}, want_text="span")
    case("candidate reps a day apart (started_at) promote", "PROMOTE",
         rows=mut(lambda r: r.update(started_at=1790726000 + 86400 * (r["rep"] > 1)) if r["label"] == "cand" else None),
         targets={("agent", 3)})
    # review round 2: fields the checks grade must be present, and the fresh-day rule is per cell
    for field in ("completed", "num_prompts", "temperature", "skip_chat_template"):
        case(f"a natural-text row without {field} is pre-protocol", "INVALID",
             rows=mut(lambda r, f=field: r.pop(f)), targets={("agent", 3)}, want_text="protocol 2")
    case("an empty prompt subset is pre-protocol", "INVALID", rows=mut(lambda r: r.update(prompt_idx=[])),
         targets={("agent", 3)}, want_text="protocol 2")
    case("a prompt subset shorter than num_prompts is pre-protocol", "INVALID",
         rows=mut(lambda r: r.update(prompt_idx=r["prompt_idx"][:1])), targets={("agent", 3)}, want_text="protocol 2")
    case("--arms cannot supply the temperature either", "INVALID",
         rows=fill(mut(lambda r: r.pop("temperature")), {"base": {"temperature": 0}, "cand": {"temperature": 0}}, None),
         targets={("agent", 3)}, want_text="protocol 2")
    day = lambda r: r.update(started_at=1790726000 + 86400 * (r["rep"] > 1)) if r["label"] == "cand" else None
    case("one candidate row without started_at holds (no fallback to dates)", "HOLD",
         rows=[dict(r) for r in mut(day)][:-1] + [{k: v for k, v in mut(day)[-1].items() if k != "started_at"}],
         targets={("agent", 3)}, want_text="started_at")
    case("a string started_at holds", "HOLD",
         rows=mut(lambda r: r.update(started_at=str(1790726000 + 86400 * (r["rep"] > 1))) if r["label"] == "cand" else None),
         targets={("agent", 3)}, want_text="started_at")
    case("a fresh day on one cell does not cover another (per-cell span)", "HOLD",
         rows=mut(lambda r: r.update(started_at=1790726000 + (86400 * (r["rep"] > 1) if r["conc"] == 3 else 60 * r["rep"]))
                  if r["label"] == "cand" else None), targets={("agent", 3)}, want_text="agent c=1")
    case("reps 9 h apart on one UTC date hold (a fresh day needs a new date too)", "HOLD",
         rows=mut(lambda r: r.update(date_utc="2026-10-01", started_at=1790726000 + 32400 * r["rep"])
                  if r["label"] == "cand" else None), targets={("agent", 3)}, want_text="fresh day")
    case("the random dataset needs no salt (non-speculative arms)", "PROMOTE",
         rows=mut(lambda r: (proto(r), r.update(dataset="random", spec=False))), targets={("agent", 3)})
    print("promotion-gate self-test " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
