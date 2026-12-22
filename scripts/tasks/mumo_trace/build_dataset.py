from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_TASKS = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_TASKS) not in sys.path:
    sys.path.insert(0, str(_TASKS))

from spec import (
    MUMO_TASKS,
    SHORT_TASK,
    DATA_HOME,
    TRAIN_DIR_NAME,
    TRAIN_FILE_FMT,
    OUT_A_DIR,
    OUT_A_FMT,
    TRACE_VARIANT_A,
    RAW_INPUT_SHA256_PREFIXES,
    RAW_INPUT_VERSION_TAG,
    EXPECTED_TRAIN_VS_EVAL_AUDIT,
    TRAIN_EVAL_AUDIT_PROPS,
)
from analyzer_mumo import analyze_mumo
from template_render import render_explanatory, audit_rendered_trace


def _sha256_prefix(path: Path, width: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:width]


def audit_raw_inputs(data_root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for task in MUMO_TASKS:
        path = data_root / TRAIN_DIR_NAME / TRAIN_FILE_FMT.format(task=task)
        rows = json.load(open(path))
        req = task.split("+")
        req3 = sum(
            1
            for r in rows
            if all(r["meta-data"]["properties"][p]["change"] > 0 for p in req)
        )
        train_audit_5 = sum(
            1
            for r in rows
            if all(
                r["meta-data"]["properties"][p]["change"] > 0
                for p in TRAIN_EVAL_AUDIT_PROPS
            )
        )
        out[task] = {
            "total": len(rows),
            "req3_pass": req3,
            "train_audit_5_pass": train_audit_5,
            "sha256_prefix": _sha256_prefix(path),
            "mtime": int(os.path.getmtime(path)),
        }
    return out


def _halt_preflight(audit: dict[str, dict]) -> None:
    bad: list[str] = []
    for task in MUMO_TASKS:
        seen = audit[task]
        want = EXPECTED_TRAIN_VS_EVAL_AUDIT[task]
        for k in ("total", "req3_pass", "train_audit_5_pass"):
            if seen[k] != want[k]:
                bad.append(f"  {task}/{k}: expected {want[k]} vs seen {seen[k]}")
        want_sha = RAW_INPUT_SHA256_PREFIXES[task]
        if seen["sha256_prefix"] != want_sha:
            bad.append(
                f"  {task}/sha256_prefix: expected {want_sha} "
                f"vs seen {seen['sha256_prefix']}"
            )
    if bad:
        print(
            "[mumo] train/evaluator gap changed: <expected> vs <seen>; "
            "this may be legitimate (data refresh) or a build bug. "
            "Review and update spec constants after confirming the new "
            "numbers."
        )
        for line in bad:
            print(line)
        print(f"\n  RAW_INPUT_VERSION_TAG (spec): {RAW_INPUT_VERSION_TAG}")
        sys.exit(1)


def _row_id(short_task: str, idx: int) -> str:
    return f"mumo_{short_task}_{idx:04d}"


def _build_one_row(raw_row: dict[str, Any], idx: int, task: str) -> dict[str, Any]:
    short_task = SHORT_TASK[task]
    row_id = _row_id(short_task, idx)
    diff = analyze_mumo(raw_row)
    completion = render_explanatory(diff)
    flags = audit_rendered_trace(completion, diff)
    if flags:
        raise BuildAuditError(row_id, flags, completion)
    md = raw_row["meta-data"]
    return {
        "row_id": row_id,
        "source_row_id": row_id,
        "task": task,
        "short_task": short_task,
        "trace_variant": TRACE_VARIANT_A,
        "instruction": raw_row["instruction"],
        "source_smiles": md["source_smiles"],
        "target_smiles": md["target_smiles"],
        "completion": completion,
        "audit_flags": [],
        "structural_mode": diff.structural_mode,
        "property_mode": diff.property_mode,
        "proxy_supports_all": diff.proxy_supports_all,
        "disjoint_components": diff.disjoint_components,
        "target_motif": diff.base.target_motif,
        "metadata_changes": diff.property_buckets.metadata_changes,
    }


class BuildAuditError(RuntimeError):
    def __init__(self, row_id: str, flags: list[str], completion: str):
        super().__init__(f"audit flags on {row_id}: {flags}")
        self.row_id = row_id
        self.flags = flags
        self.completion = completion


def build_task(
    task: str,
    data_root: Path,
    *,
    max_rows: int | None = None,
    dry_run: bool = False,
    raw_audit_entry: dict | None = None,
) -> dict[str, Any]:
    short_task = SHORT_TASK[task]
    rows_path = data_root / TRAIN_DIR_NAME / TRAIN_FILE_FMT.format(task=task)
    raw_rows = json.load(open(rows_path))
    n_total = len(raw_rows)
    n_use = n_total if max_rows is None else min(max_rows, n_total)

    out_dir = data_root / OUT_A_DIR
    out_path = out_dir / OUT_A_FMT.format(task=task)
    summary_path = out_dir / f"{task}_audit_summary.json"

    prop_mode = Counter()
    struct_mode = Counter()
    motif = Counter()
    proxy = Counter()
    audit_failures: list[tuple[str, list[str]]] = []

    t0 = time.time()
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        fout = open(out_path, "w")
    else:
        fout = None

    try:
        for i in range(n_use):
            try:
                rec = _build_one_row(raw_rows[i], i, task)
            except BuildAuditError as e:
                audit_failures.append((e.row_id, e.flags))
                if len(audit_failures) <= 5:
                    print(f"  AUDIT FAIL {e.row_id}: {e.flags}")
                if len(audit_failures) >= 5:
                    break
                continue
            prop_mode[rec["property_mode"]] += 1
            struct_mode[rec["structural_mode"]] += 1
            motif[rec["target_motif"] or "NONE"] += 1
            proxy[rec["proxy_supports_all"]] += 1
            if fout is not None:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if fout is not None:
            fout.close()

    elapsed = time.time() - t0
    if audit_failures:
        print()
        print(
            f"[mumo] BUILD HALT on task={task}: "
            f"{len(audit_failures)} row(s) failed audit "
            f"(first 5 shown above)."
        )
        if not dry_run and out_path.exists():
            out_path.unlink()
            print(f"  removed partial output: {out_path}")
        sys.exit(2)

    summary = {
        "task": task,
        "short_task": short_task,
        "rows_total_in_raw": n_total,
        "rows_built": n_use,
        "max_rows": max_rows,
        "dry_run": dry_run,
        "trace_variant": TRACE_VARIANT_A,
        "naming_convention": "named_sections_no_step_prefix",
        "raw_input_sha256_prefix": (
            raw_audit_entry["sha256_prefix"] if raw_audit_entry else None
        ),
        "raw_input_version_tag": RAW_INPUT_VERSION_TAG,
        "property_mode": dict(prop_mode),
        "structural_mode": dict(struct_mode),
        "motif_top12": motif.most_common(12),
        "proxy_supports_all": dict(proxy),
        "elapsed_seconds": round(elapsed, 1),
        "audit_failures": 0,
    }

    if not dry_run:
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"  wrote {n_use} rows → {out_path}")
        print(f"  summary             → {summary_path}")
    else:
        print(f"  DRY RUN: would write {n_use} rows → {out_path}")
    print(f"  property_mode:   {dict(prop_mode)}")
    print(f"  structural_mode: {dict(struct_mode)}")
    print(f"  proxy:           {dict(proxy)}")
    print(f"  elapsed:         {summary['elapsed_seconds']}s")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        choices=list(MUMO_TASKS) + ["all"],
        required=True,
    )
    ap.add_argument(
        "--max-rows", type=int, default=None, help="cap rows per task (dry-run helper)"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="audit-only; do not write outputs"
    )
    ap.add_argument("--data-root", type=Path, default=Path(DATA_HOME))
    args = ap.parse_args(argv)

    print(f"[mumo] preflight: auditing raw inputs under {args.data_root}")
    audit = audit_raw_inputs(args.data_root)
    _halt_preflight(audit)
    for t, a in audit.items():
        print(
            f"  {t}: total={a['total']}  req3={a['req3_pass']}  "
            f"train_audit_5={a['train_audit_5_pass']}  "
            f"sha={a['sha256_prefix']}"
        )
    print(f"  spec version tag: {RAW_INPUT_VERSION_TAG}")

    tasks = list(MUMO_TASKS) if args.task == "all" else [args.task]
    for t in tasks:
        print()
        print(f"[mumo] building {t} (max_rows={args.max_rows} dry_run={args.dry_run})")
        build_task(
            t,
            args.data_root,
            max_rows=args.max_rows,
            dry_run=args.dry_run,
            raw_audit_entry=audit[t],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
