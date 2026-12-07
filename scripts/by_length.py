"""pass@k for short vs long programs.

    PYTHONPATH=src .venv-gpu/bin/python scripts/by_length.py   # needs data/raw/test.jsonl (apps.download_apps)

Two views, written to results/by_length.json:

1. Problem level (valid for pass@k): each eval problem gets the median length of
   its official APPS solutions, in code lines (non-blank, not only a comment).
   Problems are split into thirds by that length (short / medium / long), the same
   groups for every condition, and pass@1/2/4 with 95% bootstrap CIs are computed
   per condition and group. Problems with no official solution are left out.
2. Sample level (descriptive only): the length of the code each sample actually
   produced, against the share of those samples that pass. This mixes problem
   difficulty with what the model chose to write, so it is not a pass@k.

Paired differences per group (pass@1 and pass@4, bootstrap over the group's
problems) are given for the comparisons in PAIRS.
"""

from __future__ import annotations

import json
import os
from math import comb
from pathlib import Path

import numpy as np

from codegen.data.splits import load_split
from codegen.extract import extract_code

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("RUNS", Path(os.environ["WORK"]) / "gepa-grpo-runs"))
CONDITIONS = {  # name -> (run dir, strict rebuild from a forced run)
    "C0": ("c0-instruct-1198173", False),
    "C1": ("c1-3538415-forced", True),
    "C2": ("c2-1147254", False),
    "C3": ("c3-1145976", False),
    "C4": ("c4-1147270", False),
}
GROUPS = ("short", "medium", "long")
SAMPLE_BINS = [(1, 10), (11, 20), (21, 40), (41, 10**9)]  # lines of generated code
B, SEED = 10_000, 0
PAIRS = [("C1", "C0"), ("C2", "C1"), ("C3", "C1"), ("C4", "C3"), ("C2", "C0"), ("C4", "C0")]  # (b, a): b - a


def code_lines(code: str) -> int:
    return sum(1 for line in code.splitlines() if line.strip() and not line.strip().startswith("#"))


def reference_lengths() -> dict[str, float]:
    eval_ids = {(p.source_split, p.source_id): p.uid for p in load_split("eval")}
    out = {}
    for line in open(REPO / "data" / "raw" / "test.jsonl"):
        raw = json.loads(line)
        uid = eval_ids.get(("test", raw["id"]))
        if uid is None:
            continue
        sols = raw.get("solutions") or []
        if isinstance(sols, str):
            try:
                sols = json.loads(sols)
            except json.JSONDecodeError:
                sols = []
        lens = [code_lines(s) for s in sols if isinstance(s, str) and s.strip()]
        if lens:
            out[uid] = float(np.median(lens))
    return out


def load(run: str, strict: bool) -> dict[tuple[str, int], dict]:
    d = RUNS / run
    gens = {(g["uid"], g["sample"]): g for g in map(json.loads, open(d / "generations.jsonl"))}
    rows = {}
    for s in map(json.loads, open(d / "scores.jsonl")):
        key = (s["uid"], s["sample"])
        g = gens[key]
        forced = strict and g.get("forced")
        code = None if forced else extract_code(g["text"]).code
        rows[key] = {"passed": False if forced else bool(s["passed_all"]),
                     "code_lines": code_lines(code) if code else None}
    return rows


def pass_at_k(c: np.ndarray, n: int, k: int) -> np.ndarray:
    return np.array([1 - comb(n - m, k) / comb(n, k) for m in c])


def ci(x: np.ndarray, rng) -> list[float]:
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return [round(float(q), 4) for q in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def main() -> None:
    ref = reference_lengths()
    problems = load_split("eval")
    uids = sorted(p.uid for p in problems if p.uid in ref)
    difficulty = {p.uid: p.difficulty for p in problems}
    lengths = np.array([ref[u] for u in uids])
    cuts = np.percentile(lengths, [100 / 3, 200 / 3])
    group = {u: GROUPS[int(np.searchsorted(cuts, ref[u], side="right"))] for u in uids}

    out = {
        "problems_with_reference": len(uids), "problems_without_reference": len(problems) - len(uids),
        "reference_length": "median code lines (non-blank, non-comment) over the official APPS solutions",
        "tertile_cuts_lines": [float(c) for c in cuts],
        "groups": {}, "sample_level": {},
    }
    for g in GROUPS:
        members = [u for u in uids if group[u] == g]
        out["groups"][g] = {
            "problems": len(members),
            "lines_range": [float(min(ref[u] for u in members)), float(max(ref[u] for u in members))],
            "difficulty": {d: sum(difficulty[u] == d for u in members) for d in ("introductory", "interview", "competition")},
            "conditions": {},
        }

    runs = {c: load(*v) for c, v in CONDITIONS.items()}
    n = max(s for _, s in runs["C1"]) + 1
    for g in GROUPS:
        members = [u for u in uids if group[u] == g]
        cnt = {c: np.array([sum(rows[(u, i)]["passed"] for i in range(n)) for u in members]) for c, rows in runs.items()}
        diffs = {}
        for b, a in PAIRS:
            rng = np.random.default_rng(SEED)
            diffs[f"{b} - {a}"] = {}
            for k in (1, 4):
                x = pass_at_k(cnt[b], n, k) - pass_at_k(cnt[a], n, k)
                diffs[f"{b} - {a}"][f"pass@{k}"] = {"mean": round(float(x.mean()), 4), "ci95": ci(x, rng)}
        rng = np.random.default_rng(SEED)
        q = {c: pass_at_k(v, n, 1) for c, v in cnt.items()}
        inter = (q["C4"] - q["C3"]) - (q["C2"] - q["C1"])
        diffs["interaction (C4-C3)-(C2-C1)"] = {"pass@1": {"mean": round(float(inter.mean()), 4), "ci95": ci(inter, rng)}}
        out["groups"][g]["differences"] = diffs
    for c, rows in runs.items():
        for g in GROUPS:
            members = [u for u in uids if group[u] == g]
            passed = np.array([sum(rows[(u, i)]["passed"] for i in range(n)) for u in members])
            rng = np.random.default_rng(SEED)
            res = {}
            for k in (1, 2, 4):
                x = pass_at_k(passed, n, k)
                res[f"pass@{k}"] = {"mean": round(float(x.mean()), 4), "ci95": ci(x, rng)}
            out["groups"][g]["conditions"][c] = res

        bins = {}
        with_code = [r for r in rows.values() if r["code_lines"]]
        for lo, hi in SAMPLE_BINS:
            sel = [r for r in with_code if lo <= r["code_lines"] <= hi]
            label = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
            bins[label] = {"samples": len(sel),
                           "pass_rate": round(float(np.mean([r["passed"] for r in sel])), 4) if sel else None}
        out["sample_level"][c] = {
            "samples_with_code": len(with_code),
            "median_code_lines": float(np.median([r["code_lines"] for r in with_code])),
            "bins": bins,
        }

    # How much of the length effect is difficulty? Spearman-free summary: median lines per difficulty.
    out["median_reference_lines_by_difficulty"] = {
        d: float(np.median([ref[u] for u in uids if difficulty[u] == d])) for d in ("introductory", "interview", "competition")}

    path = REPO / "results" / "by_length.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
