from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
_SRC = _REPO / "src" / "x_r1"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from codon_utils import (
    TARGET_CAI,
    apply_codon_edits,
    best_cai_cds,
    cai,
    clean_cds,
    dp_gc_cai_teacher,
    execute_answer_sparse,
    gc_count,
    gc_content,
    greedy_cai_teacher,
    protein_hash,
    render_answer_sparse_completion,
    render_prompt,
    render_trace_completion,
    score_codon_answer,
    synonymous,
    translate_cds,
    validate_cds,
)

DEFAULT_DATA_ROOT = os.environ.get(
    "DATA_ROOT",
    "data",
)
DEFAULT_OUTPUT_ROOT = os.path.join(DEFAULT_DATA_ROOT, "codon_edit")
CODONBERT_BASE = (
    "https://raw.githubusercontent.com/Sanofi-Public/CodonBERT/refs/heads/master/"
    "benchmarks/CodonBERT/data/pre-train"
)
DEFAULT_TRAIN_URL = f"{CODONBERT_BASE}/train_samples.csv"
DEFAULT_EVAL_URL = f"{CODONBERT_BASE}/eval.csv"
DATA_VERSION = "codon"


def _data_version(args) -> str:
    return str(getattr(args, "data_version", DATA_VERSION) or DATA_VERSION)


def _row_gc_band(row: dict[str, Any]) -> tuple[int | None, int | None]:
    if row.get("gc_min_count") is None or row.get("gc_max_count") is None:
        return None, None
    return int(row["gc_min_count"]), int(row["gc_max_count"])


def _download_if_missing(path: Path, url: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[codon-build] downloading {url} -> {path}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as src, path.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
    except Exception:
        if path.exists():
            path.unlink()
        raise


def _iter_csv_sequences(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in ("Seq1", "Seq2"):
                value = row.get(key)
                if value:
                    yield clean_cds(value, allow_dna=True)


def _target_for_cai(cai_in: float, args) -> float:
    target_delta = float(getattr(args, "target_delta", 0.0) or 0.0)
    if target_delta > 0:
        return min(float(getattr(args, "target_cai_cap", 0.99)), cai_in + target_delta)
    return float(args.target_cai)


def _gc_band_for_seq(seq: str, args) -> tuple[int, int]:
    in_count = gc_count(seq)
    lo = max(0, in_count - int(getattr(args, "gc_window_lower_nt", 9)))
    hi = min(
        len(clean_cds(seq)), in_count + int(getattr(args, "gc_window_upper_nt", 6))
    )
    return lo, hi


def _candidate_from_seq(
    seq: str, split: str, source_idx: int, args
) -> tuple[dict[str, Any] | None, str]:
    checked = validate_cds(seq)
    if not checked["valid"]:
        return None, checked["reason"]
    codon_len = len(seq) // 3
    if codon_len > args.max_codons:
        return None, "too_long"
    cai_in = cai(seq)
    if cai_in >= float(getattr(args, "input_cai_max", args.target_cai)):
        return None, "input_cai_high"
    target_cai = _target_for_cai(cai_in, args)
    if target_cai <= cai_in + 1e-12:
        return None, "no_improvement_target"
    teacher_mode = str(getattr(args, "teacher_mode", "cai"))
    if teacher_mode == "gc_window":
        gc_min_count, gc_max_count = _gc_band_for_seq(seq, args)
        teacher = dp_gc_cai_teacher(
            seq,
            target_cai=target_cai,
            gc_min_count=gc_min_count,
            gc_max_count=gc_max_count,
            max_edits=args.max_teacher_edits,
        )
    elif teacher_mode == "cai":
        teacher = greedy_cai_teacher(
            seq, target_cai=target_cai, max_edits=args.max_teacher_edits
        )
    else:
        return None, f"unknown_teacher_mode:{teacher_mode}"
    if not teacher["success"]:
        return None, str(teacher.get("reason") or "teacher_failed")
    target = teacher["target_cds"]
    protein = translate_cds(seq)
    phash = protein_hash(protein)
    edits = teacher["edits"]
    if not edits:
        return None, "no_op"
    record = {
        "origin": "codonbert",
        "source_split": split,
        "source_idx": source_idx,
        "task": "codon_cai",
        "input_cds": seq,
        "target_cds": target,
        "protein": protein,
        "protein_hash": phash,
        "codon_length": codon_len,
        "cai_in": cai_in,
        "target_cai": target_cai,
        "target_delta": target_cai - cai_in,
        "cai_target": teacher["cai_target"],
        "gc_in": gc_content(seq),
        "gc_target": gc_content(target),
        "gc_count_in": gc_count(seq),
        "gc_count_target": gc_count(target),
        "edit_count": len(edits),
        "max_teacher_edits": args.max_teacher_edits,
        "codon_edits": [edit.to_dict() for edit in edits],
        "teacher_mode": teacher_mode,
    }
    if teacher_mode == "gc_window":
        record.update(
            {
                "gc_min_count": int(teacher["gc_min_count"]),
                "gc_max_count": int(teacher["gc_max_count"]),
                "best_unconstrained_gc": float(teacher["best_unconstrained_gc"]),
                "best_unconstrained_gc_count": int(
                    teacher["best_unconstrained_gc_count"]
                ),
                "best_unconstrained_in_band": bool(
                    teacher["best_unconstrained_in_band"]
                ),
            }
        )
    else:
        best = best_cai_cds(seq)
        record.update(
            {
                "best_unconstrained_gc": gc_content(best),
                "best_unconstrained_gc_count": gc_count(best),
                "best_unconstrained_in_band": None,
            }
        )
    return record, "ok"


def _load_candidates(
    path: Path, split: str, args
) -> tuple[list[dict[str, Any]], Counter]:
    candidates_by_protein: dict[str, dict[str, Any]] = {}
    stats: Counter = Counter()
    for idx, seq in enumerate(_iter_csv_sequences(path)):
        stats["raw"] += 1
        checked = validate_cds(seq)
        if not checked["valid"]:
            stats[f"drop_{checked['reason']}"] += 1
            continue
        if len(seq) // 3 > args.max_codons:
            stats["drop_too_long"] += 1
            continue
        try:
            protein = translate_cds(seq)
        except ValueError as exc:
            stats[f"drop_translate:{exc}"] += 1
            continue
        phash = protein_hash(protein)
        if cai(seq) >= float(getattr(args, "input_cai_max", args.target_cai)):
            stats["drop_input_cai_high"] += 1
            continue
        cand, reason = _candidate_from_seq(seq, split, idx, args)
        if cand is None:
            stats[f"drop_{reason}"] += 1
            continue
        prev = candidates_by_protein.get(phash)
        if prev is None:
            candidates_by_protein[phash] = cand
            stats["candidate"] += 1
        else:
            stats["drop_duplicate_protein"] += 1
            if cand["cai_in"] < prev["cai_in"]:
                candidates_by_protein[phash] = cand
    return list(candidates_by_protein.values()), stats


def _quantile_edges(values: list[float], bins: int) -> list[float]:
    if not values:
        return []
    xs = sorted(values)
    edges = []
    for i in range(1, bins):
        idx = min(len(xs) - 1, int(round(i * (len(xs) - 1) / bins)))
        edges.append(xs[idx])
    return edges


def _bin(value: float, edges: list[float]) -> int:
    out = 0
    for edge in edges:
        if value <= edge:
            return out
        out += 1
    return out


def _stratified_pick(
    rows: list[dict[str, Any]], n: int, seed: int
) -> list[dict[str, Any]]:
    if len(rows) < n:
        raise ValueError(f"need {n} rows but only {len(rows)} candidates survived")
    rng = random.Random(seed)
    len_edges = _quantile_edges([float(r["codon_length"]) for r in rows], 5)
    cai_edges = _quantile_edges([float(r["cai_in"]) for r in rows], 5)
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            _bin(float(row["codon_length"]), len_edges),
            _bin(float(row["cai_in"]), cai_edges),
        )
        buckets.setdefault(key, []).append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    order = sorted(buckets)
    picked: list[dict[str, Any]] = []
    cursors = {key: 0 for key in order}
    while len(picked) < n and any(cursors[key] < len(buckets[key]) for key in order):
        for key in order:
            cursor = cursors[key]
            if cursor < len(buckets[key]):
                picked.append(buckets[key][cursor])
                cursors[key] += 1
                if len(picked) == n:
                    break
    if len(picked) != n:
        raise ValueError(
            f"stratified sampler produced {len(picked)} rows, expected {n}"
        )
    return picked


def _materialize_rows(
    rows: list[dict[str, Any]], split: str, arm: str, args
) -> list[dict[str, Any]]:
    out = []
    data_version = _data_version(args)
    for i, row in enumerate(rows):
        rid = f"codon_{split}_{i:04d}"
        gc_min_count, gc_max_count = _row_gc_band(row)
        edits = [SimpleNamespace(**edit) for edit in row["codon_edits"]]
        completion = (
            render_answer_sparse_completion(row["input_cds"], edits)
            if arm == "answer"
            else render_trace_completion(
                row["input_cds"],
                row["target_cds"],
                edits,
                target_cai=float(row["target_cai"]),
                gc_min_count=gc_min_count,
                gc_max_count=gc_max_count,
            )
        )
        record = {
            **row,
            "row_id": rid,
            "split": split,
            "prompt": render_prompt(
                row["input_cds"],
                target_cai=float(row["target_cai"]),
                gc_min_count=gc_min_count,
                gc_max_count=gc_max_count,
            ),
            "completion": completion,
            "trace_variant": f"codon_{arm}_{data_version}",
        }
        out.append(record)
    return out


def _eval_rows(
    rows: list[dict[str, Any]], args, split: str = "eval"
) -> list[dict[str, Any]]:
    out = []
    data_version = _data_version(args)
    for i, row in enumerate(rows):
        gc_min_count, gc_max_count = _row_gc_band(row)
        record = {
            **row,
            "row_id": f"codon_{split}_{i:04d}",
            "split": split,
            "prompt": render_prompt(
                row["input_cds"],
                target_cai=float(row["target_cai"]),
                gc_min_count=gc_min_count,
                gc_max_count=gc_max_count,
            ),
            "trace_variant": f"codon_{split}_{data_version}",
        }
        record.pop("completion", None)
        out.append(record)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _audit_row(row: dict[str, Any], completion: str) -> list[dict[str, Any]]:
    failures = []
    edits = row["codon_edits"]
    gc_min_count, gc_max_count = _row_gc_band(row)
    try:
        replay = apply_codon_edits(row["input_cds"], edits)
    except Exception as exc:
        replay = ""
        failures.append({"kind": "replay_exception", "detail": str(exc)})
    if replay and replay != row["target_cds"]:
        failures.append(
            {"kind": "replay_not_target", "detail": "edited CDS != target_cds"}
        )
    executed = execute_answer_sparse(completion, row["input_cds"])
    if not executed["valid"]:
        failures.append(
            {
                "kind": f"sparse_invalid:{executed['reason']}",
                "detail": "answer sparse edits did not parse/execute",
            }
        )
    elif executed["cds"] != row["target_cds"]:
        failures.append(
            {
                "kind": "sparse_not_target",
                "detail": "executed sparse edits CDS != target_cds",
            }
        )
    for edit in edits:
        before = edit["before"]
        after = edit["after"]
        aa = edit.get("aa")
        if not synonymous(before, after):
            failures.append(
                {
                    "kind": "nonsynonymous_edit",
                    "detail": f"{before}->{after}",
                    "aa": aa or "?",
                }
            )
        if aa and (aa != translate_codon(before) or aa != translate_codon(after)):
            failures.append(
                {"kind": "aa_mismatch", "detail": f"{before}/{after} aa={aa}", "aa": aa}
            )
    outcome = score_codon_answer(
        row["input_cds"],
        row["target_cds"],
        target_cai=float(row["target_cai"]),
        similarity_weight=0.3,
        gc_min_count=gc_min_count,
        gc_max_count=gc_max_count,
    )
    if not outcome["success"]:
        failures.append(
            {
                "kind": f"target_not_success:{outcome['reason']}",
                "detail": "target fails hard gate",
            }
        )
    return failures


def translate_codon(codon: str) -> str:
    from codon_utils import GENETIC_CODE

    return GENETIC_CODE.get(codon, "?")


def _audit_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = []
    for row in rows:
        for failure in _audit_row(row, row["completion"]):
            failures.append(
                {
                    "row_id": row.get("row_id"),
                    "kind": failure["kind"],
                    "detail": failure["detail"],
                    "codon_length": row.get("codon_length"),
                    "edit_count": row.get("edit_count"),
                    "near_edit_cap": int(row.get("edit_count", 0))
                    >= 0.8 * int(row.get("max_teacher_edits", 16)),
                    "aa": failure.get("aa", ""),
                    "source_idx": row.get("source_idx"),
                }
            )
    by_kind = Counter(f["kind"] for f in failures)
    by_length = Counter(
        "<=60"
        if int(f["codon_length"]) <= 60
        else "60-80"
        if int(f["codon_length"]) <= 80
        else "80-120"
        if int(f["codon_length"]) <= 120
        else ">120"
        for f in failures
    )
    by_edit_count = Counter(str(f["edit_count"]) for f in failures)
    by_aa = Counter(str(f.get("aa") or "unknown") for f in failures)
    return {
        "passed": not failures,
        "failure_count": len(failures),
        "by_kind": dict(by_kind),
        "by_length_bucket": dict(by_length),
        "by_edit_count": dict(by_edit_count),
        "by_aa": dict(by_aa),
        "examples": failures[:25],
    }


def _audit_target_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    materialized = []
    for i, row in enumerate(rows):
        materialized.append(
            {
                **row,
                "row_id": row.get("row_id", f"audit_{i:04d}"),
                "completion": render_answer_sparse_completion(
                    row["input_cds"], row["codon_edits"]
                ),
            }
        )
    return _audit_rows(materialized)


def build(args) -> dict[str, Any]:
    data_version = _data_version(args)
    output_root = Path(args.output_root)
    raw_dir = output_root / "raw"
    train_csv = (
        Path(args.train_csv) if args.train_csv else raw_dir / "train_samples.csv"
    )
    eval_csv = Path(args.eval_csv) if args.eval_csv else raw_dir / "eval.csv"
    if not args.train_csv:
        _download_if_missing(train_csv, args.train_url)
    if not args.eval_csv:
        _download_if_missing(eval_csv, args.eval_url)

    train_candidates, train_stats = _load_candidates(train_csv, "train", args)
    eval_candidates, eval_stats = _load_candidates(eval_csv, "eval", args)

    train_rows = _stratified_pick(train_candidates, args.train_n, args.seed)
    train_hashes = {r["protein_hash"] for r in train_rows}
    eval_pool = [r for r in eval_candidates if r["protein_hash"] not in train_hashes]
    eval_rows = _stratified_pick(eval_pool, args.eval_n, args.seed + 17)
    eval_hashes = {r["protein_hash"] for r in eval_rows}
    leak = train_hashes & eval_hashes
    if leak:
        raise AssertionError(f"protein leakage across train/eval: {len(leak)}")
    dev_rows: list[dict[str, Any]] = []
    if int(getattr(args, "dev_n", 0) or 0) > 0:
        heldout_hashes = train_hashes | eval_hashes
        dev_pool = [
            r for r in eval_candidates if r["protein_hash"] not in heldout_hashes
        ]
        if len(dev_pool) < int(args.dev_n) and bool(
            getattr(args, "dev_fallback_train_pool", False)
        ):
            train_dev_pool = [
                r for r in train_candidates if r["protein_hash"] not in heldout_hashes
            ]
            dev_pool = dev_pool + train_dev_pool
        dev_rows = _stratified_pick(dev_pool, int(args.dev_n), args.seed + 29)
        dev_hashes = {r["protein_hash"] for r in dev_rows}
        if train_hashes & dev_hashes or eval_hashes & dev_hashes:
            raise AssertionError("protein leakage across train/eval/dev")

    train_answer = _materialize_rows(train_rows, "train", "answer", args)
    train_trace = _materialize_rows(train_rows, "train", "trace", args)
    eval_out = _eval_rows(eval_rows, args, "eval")
    dev_out = _eval_rows(dev_rows, args, "dev") if dev_rows else []
    train_answer_audit = _audit_rows(train_answer)
    train_trace_audit = _audit_rows(train_trace)
    eval_target_audit = _audit_target_rows(eval_rows)
    dev_target_audit = (
        _audit_target_rows(dev_rows)
        if dev_rows
        else {"passed": True, "failure_count": 0}
    )
    if (
        not train_answer_audit["passed"]
        or not train_trace_audit["passed"]
        or not eval_target_audit["passed"]
        or not dev_target_audit["passed"]
    ):
        audit = {
            "answer": train_answer_audit,
            "trace": train_trace_audit,
            "eval_target": eval_target_audit,
            "dev_target": dev_target_audit,
        }
        raise AssertionError(
            f"Codon teacher audit failed: {json.dumps(audit, ensure_ascii=False)[:2000]}"
        )
    summary = {
        "task": "codon_cai",
        "data_version": data_version,
        "answer_format": "sparse_edit_v1",
        "prompt_format": "indexed_codons_v1",
        "teacher_mode": str(getattr(args, "teacher_mode", "cai")),
        "target_cai_mode": "relative_delta"
        if float(getattr(args, "target_delta", 0.0) or 0.0) > 0
        else "absolute",
        "target_cai": args.target_cai,
        "target_delta": float(getattr(args, "target_delta", 0.0) or 0.0),
        "target_cai_cap": float(getattr(args, "target_cai_cap", 0.99)),
        "input_cai_max": float(getattr(args, "input_cai_max", args.target_cai)),
        "train_n": len(train_rows),
        "eval_n": len(eval_rows),
        "dev_n": len(dev_rows),
        "dev_source_split_counts": dict(
            Counter(r.get("source_split", "unknown") for r in dev_rows)
        ),
        "dev_fallback_train_pool": bool(
            getattr(args, "dev_fallback_train_pool", False)
        ),
        "seed": args.seed,
        "max_codons": args.max_codons,
        "max_teacher_edits": args.max_teacher_edits,
        "gc_window_lower_nt": int(getattr(args, "gc_window_lower_nt", 0) or 0),
        "gc_window_upper_nt": int(getattr(args, "gc_window_upper_nt", 0) or 0),
        "protein_disjoint": True,
        "teacher_audit": {
            "answer": train_answer_audit,
            "trace": train_trace_audit,
            "eval_target": eval_target_audit,
            "dev_target": dev_target_audit,
        },
        "train_stats": dict(train_stats),
        "eval_stats": dict(eval_stats),
        "train_teacher_fail_rate": _teacher_fail_rate(train_stats),
        "eval_teacher_fail_rate": _teacher_fail_rate(eval_stats),
        "train_edit_count": _dist([r["edit_count"] for r in train_rows]),
        "eval_edit_count": _dist([r["edit_count"] for r in eval_rows]),
        "dev_edit_count": _dist([r["edit_count"] for r in dev_rows]),
        "train_codon_length": _dist([r["codon_length"] for r in train_rows]),
        "eval_codon_length": _dist([r["codon_length"] for r in eval_rows]),
        "dev_codon_length": _dist([r["codon_length"] for r in dev_rows]),
        "train_cai_in": _dist([r["cai_in"] for r in train_rows]),
        "eval_cai_in": _dist([r["cai_in"] for r in eval_rows]),
        "dev_cai_in": _dist([r["cai_in"] for r in dev_rows]),
        "train_target_cai": _dist([r["target_cai"] for r in train_rows]),
        "eval_target_cai": _dist([r["target_cai"] for r in eval_rows]),
        "dev_target_cai": _dist([r["target_cai"] for r in dev_rows]),
        "train_cai_delta": _dist([r["target_delta"] for r in train_rows]),
        "eval_cai_delta": _dist([r["target_delta"] for r in eval_rows]),
        "dev_cai_delta": _dist([r["target_delta"] for r in dev_rows]),
        "train_gc_binding_rate": _binding_rate(train_rows),
        "eval_gc_binding_rate": _binding_rate(eval_rows),
        "dev_gc_binding_rate": _binding_rate(dev_rows),
        "train_gc_count_target": _dist([r["gc_count_target"] for r in train_rows]),
        "eval_gc_count_target": _dist([r["gc_count_target"] for r in eval_rows]),
        "dev_gc_count_target": _dist([r["gc_count_target"] for r in dev_rows]),
    }
    if not args.no_write:
        _write_jsonl(output_root / "train" / "sft_answer.jsonl", train_answer)
        _write_jsonl(output_root / "train" / "sft_trace.jsonl", train_trace)
        _write_jsonl(output_root / "train" / "grpo_answer.jsonl", train_answer)
        _write_jsonl(output_root / "train" / "grpo_trace.jsonl", train_trace)
        _write_json(output_root / "eval" / "test.json", eval_out)
        if dev_out:
            _write_json(output_root / "eval" / "dev.json", dev_out)
        _write_json(output_root / "audit_summary.json", summary)
    return summary


def _dist(values):
    xs = sorted(float(x) for x in values)
    if not xs:
        return {"n": 0}
    n = len(xs)
    return {
        "n": n,
        "mean": sum(xs) / n,
        "min": xs[0],
        "p50": xs[n // 2],
        "p90": xs[min(n - 1, int(0.9 * n))],
        "max": xs[-1],
    }


def _teacher_fail_rate(stats: Counter) -> float:
    denom = max(
        1,
        stats.get("candidate", 0)
        + stats.get("drop_target_unreachable_with_edit_cap", 0),
    )
    return float(stats.get("drop_target_unreachable_with_edit_cap", 0)) / denom


def _binding_rate(rows: list[dict[str, Any]]) -> float | None:
    vals = [
        r.get("best_unconstrained_in_band")
        for r in rows
        if r.get("best_unconstrained_in_band") is not None
    ]
    if not vals:
        return None
    return sum(1 for v in vals if not bool(v)) / len(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    ap.add_argument("--data_version", default=DATA_VERSION)
    ap.add_argument("--train_csv")
    ap.add_argument("--eval_csv")
    ap.add_argument("--train_url", default=DEFAULT_TRAIN_URL)
    ap.add_argument("--eval_url", default=DEFAULT_EVAL_URL)
    ap.add_argument("--train_n", type=int, default=350)
    ap.add_argument("--eval_n", type=int, default=300)
    ap.add_argument("--dev_n", type=int, default=119)
    ap.add_argument(
        "--dev_fallback_train_pool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If eval candidates cannot supply dev_n after train/eval disjointing, fill dev from unused train candidates.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target_cai", type=float, default=TARGET_CAI)
    ap.add_argument("--target_delta", type=float, default=0.08)
    ap.add_argument("--target_cai_cap", type=float, default=0.99)
    ap.add_argument("--input_cai_max", type=float, default=0.99)
    ap.add_argument("--max_codons", type=int, default=100)
    ap.add_argument("--max_teacher_edits", type=int, default=16)
    ap.add_argument("--teacher_mode", choices=["cai", "gc_window"], default="cai")
    ap.add_argument("--gc_window_lower_nt", type=int, default=9)
    ap.add_argument("--gc_window_upper_nt", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="40 train / 20 eval")
    ap.add_argument("--no_write", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.train_n = 40
        args.eval_n = 20
    summary = build(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
