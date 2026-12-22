from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import spec
from analyzer_tdc import build_facts, canonical
from template_render import render
from audit import audit_trace_rows


def _load_raw_pairs(task: str) -> list[tuple[str, str]]:
    with (Path(spec.RAW_DIR) / f"{task}.tab").open(newline="") as f:
        return [
            (row["input"], row["output"]) for row in csv.DictReader(f, delimiter="\t")
        ]


def _prompt(task: str, source_canon: str) -> str:
    return (
        f"Modify the molecule provided below (as SMILES) to "
        f"{spec.TASK_OBJECTIVE[task]}.\n\n"
        f"Input molecule (SMILES): {source_canon}"
    )


def _stratified_pick(
    sources: list[str], ha: dict[str, int], n: int, rng: np.random.Generator
) -> list[str]:
    if len(sources) <= n:
        return list(sources)
    vals = np.array([ha[s] for s in sources])
    edges = np.quantile(vals, np.linspace(0, 1, spec.N_STRATA + 1))
    bins: dict[int, list[str]] = defaultdict(list)
    for s in sources:
        b = int(
            np.clip(
                np.searchsorted(edges, ha[s], side="right") - 1, 0, spec.N_STRATA - 1
            )
        )
        bins[b].append(s)
    for b in bins:
        rng.shuffle(bins[b])
    picked: list[str] = []
    cursors = {b: 0 for b in bins}
    order = sorted(bins)
    while len(picked) < n and any(cursors[b] < len(bins[b]) for b in order):
        for b in order:
            if cursors[b] < len(bins[b]):
                picked.append(bins[b][cursors[b]])
                cursors[b] += 1
                if len(picked) >= n:
                    break
    return picked


def build_task(task: str, n_train: int, n_test: int, out: bool = True) -> dict:
    rng = np.random.default_rng(spec.SPLIT_SEED)
    raw = _load_raw_pairs(task)

    src_targets: dict[str, list[str]] = defaultdict(list)
    src_ha: dict[str, int] = {}
    for si, so in raw:
        cs, ct = canonical(si), canonical(so)
        if cs is None or ct is None or cs == ct:
            continue
        if cs not in src_ha:
            src_ha[cs] = Chem.MolFromSmiles(cs).GetNumHeavyAtoms()
        src_targets[cs].append(ct)

    sources = list(src_targets)
    rng.shuffle(sources)
    test_pool_size = min(len(sources), int(n_test * 1.5) + 50)
    test_pool = sources[:test_pool_size]
    train_pool = sources[test_pool_size:]

    def _materialize(pool: list[str], n: int, split: str) -> list[dict]:
        want_sources = _stratified_pick(pool, src_ha, int(n * 1.3) + 20, rng)
        rows: list[dict] = []
        for s in want_sources:
            t = src_targets[s][rng.integers(len(src_targets[s]))]
            facts = build_facts(task, s, t)
            if facts is None or facts.signed_delta <= 0:
                continue
            completion, meta = render(facts)
            rid = spec.row_id(task, split, len(rows))
            rows.append(
                {
                    "row_id": rid,
                    "task": task,
                    "prompt": _prompt(task, facts.source_canon),
                    "input_smiles": facts.source_canon,
                    "target_smiles": facts.target_canon,
                    "completion": completion,
                    "trace_variant": spec.TRACE_VARIANT,
                    "facts": facts.__dict__,
                    **meta,
                }
            )
            if len(rows) >= n:
                break
        return rows

    test_rows = _materialize(test_pool, n_test, "test")
    train_rows = _materialize(train_pool, n_train, "train")

    train_src = {r["input_smiles"] for r in train_rows}
    test_src = {r["input_smiles"] for r in test_rows}
    leak = train_src & test_src
    assert not leak, f"{task}: {len(leak)} sources leaked across split"

    audit = audit_trace_rows(train_rows, task)

    if out:
        for d in (spec.TRAIN_DIR, spec.TEST_DIR, spec.TRACE_DIR, spec.AUDIT_DIR):
            Path(d).mkdir(parents=True, exist_ok=True)
        trace_path = Path(spec.TRACE_DIR) / spec.TRACE_FILE_FMT.format(task=task)
        with open(trace_path, "w", encoding="utf-8") as fo:
            for r in train_rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(
            Path(spec.TRAIN_DIR) / spec.TRAIN_FILE_FMT.format(task=task),
            "w",
            encoding="utf-8",
        ) as fo:
            json.dump(train_rows, fo, ensure_ascii=False, indent=1)
        test_out = [
            {
                "row_id": r["row_id"],
                "task": task,
                "prompt": r["prompt"],
                "source_smiles": r["input_smiles"],
                "gold_target_smiles": r["target_smiles"],
                "prop_value_source": r["prop_value_source"],
                "gold_prop_value_target": r["prop_value_target"],
                "oracle_name": r["oracle_name"],
                "oracle_version": r["oracle_version"],
            }
            for r in test_rows
        ]
        with open(
            Path(spec.TEST_DIR) / spec.TEST_FILE_FMT.format(task=task),
            "w",
            encoding="utf-8",
        ) as fo:
            json.dump(test_out, fo, ensure_ascii=False, indent=1)
        with open(
            Path(spec.AUDIT_DIR) / spec.AUDIT_FILE_FMT.format(task=task),
            "w",
            encoding="utf-8",
        ) as fo:
            json.dump(audit, fo, ensure_ascii=False, indent=2)

    return {
        "task": task,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_unique_sources": len(sources),
        "audit": audit,
        "sample_completion": train_rows[0]["completion"] if train_rows else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(spec.TDC_TASKS))
    ap.add_argument("--n_train", type=int, default=spec.N_TRAIN_PER_TASK)
    ap.add_argument("--n_test", type=int, default=spec.N_TEST_PER_TASK)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="tiny build (40 train / 20 test), no file output",
    )
    ap.add_argument("--out", type=Path, default=Path("build/tdc-pairs"))
    args = ap.parse_args()
    spec.TRAIN_DIR = args.out / "train"
    spec.TEST_DIR = args.out / "test"
    spec.AUDIT_DIR = args.out / "checks"
    spec.TRACE_DIR = args.out / "repo"

    n_train, n_test, out = args.n_train, args.n_test, True
    if args.smoke:
        n_train, n_test, out = 40, 20, False

    summary = {}
    for task in args.tasks:
        res = build_task(task, n_train, n_test, out=out)
        summary[task] = {k: v for k, v in res.items() if k != "sample_completion"}
        print(f"\n===== {task} =====")
        print(
            f"train={res['n_train']} test={res['n_test']} "
            f"unique_sources={res['n_unique_sources']}"
        )
        print("audit:", json.dumps(res["audit"], ensure_ascii=False))
        print("--- sample completion ---")
        print(res["sample_completion"])
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
