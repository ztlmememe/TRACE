from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src" / "x_r1"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from consistency.mumo_sftb_verifier import score_completion_sftb


def task_of(path: Path) -> str:
    m = re.search(r"predictions_(?:seen|unseen)_(.+)\.jsonl$", path.name)
    if not m:
        raise ValueError(f"cannot infer task from {path.name}")
    return m.group(1)


def split_of(path: Path) -> str:
    m = re.search(r"predictions_(seen|unseen)_", path.name)
    return m.group(1) if m else "?"


def model_of(path: Path) -> str:
    parts = path.parts
    for i, p in enumerate(parts):
        if p in ("eval", "eval_3seed"):
            return parts[i - 1]
    return path.parent.name


def scan_file(path: Path, limit: Optional[int]) -> dict[str, Any]:
    task = task_of(path)
    agg = defaultdict(float)
    n = n_valid = n_succ = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if limit and n >= limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            comp = row.get("raw_output", "") or ""
            s_in = row.get("source_smiles", "") or ""
            s_out = row.get("model_smiles", "") or ""
            sc = score_completion_sftb(comp, s_in, s_out, subtask=task)
            n += 1
            if not row.get("invalid", False) and s_out:
                n_valid += 1
            if row.get("success_3prop", False):
                n_succ += 1
            for k in ("A_gate", "C_format", "K_claim", "D_execute", "B"):
                agg[k] += getattr(sc, k)
            for k in ("k_target", "k_prop_dir", "k_struct", "d_group", "d_preserve"):
                agg[k] += getattr(sc, k)
    out = {
        "n": n,
        "task": task,
        "split": split_of(path),
        "valid_rate": n_valid / n if n else 0.0,
        "success_rate": n_succ / n if n else 0.0,
    }
    for k in (
        "A_gate",
        "C_format",
        "K_claim",
        "D_execute",
        "B",
        "k_target",
        "k_prop_dir",
        "k_struct",
        "d_group",
        "d_preserve",
    ):
        out[k] = agg[k] / n if n else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    results: dict[str, dict[str, dict]] = defaultdict(dict)
    for p in args.preds:
        if not p.exists():
            print(f"[skip] missing {p}", file=sys.stderr)
            continue
        r = scan_file(p, args.limit)
        results[model_of(p)][f"{r['split']}/{r['task']}"] = r
        print(
            f"[done] {model_of(p)} {r['split']}/{r['task']} n={r['n']} "
            f"A={r['A_gate']:.3f} C={r['C_format']:.3f} K={r['K_claim']:.3f} "
            f"D={r['D_execute']:.3f} B={r['B']:.3f}",
            file=sys.stderr,
        )

    print(
        f"\n{'model':46}{'cell':14}{'n':>5}{'val%':>6}{'SR%':>6}"
        f"{'A':>7}{'C':>7}{'K':>7}{'D':>7}{'B':>7}   (K=kt/kp/ks  D=dg/dp)"
    )
    for model in sorted(results):
        acc = defaultdict(float)
        ns = 0
        for cell in sorted(results[model]):
            r = results[model][cell]
            print(
                f"{model:46}{cell:14}{r['n']:>5}{r['valid_rate'] * 100:>6.0f}{r['success_rate'] * 100:>6.0f}"
                f"{r['A_gate']:>7.3f}{r['C_format']:>7.3f}{r['K_claim']:>7.3f}"
                f"{r['D_execute']:>7.3f}{r['B']:>7.3f}   "
                f"K={r['k_target']:.2f}/{r['k_prop_dir']:.2f}/{r['k_struct']:.2f} "
                f"D={r['d_group']:.2f}/{r['d_preserve']:.2f}"
            )
            for k in (
                "A_gate",
                "C_format",
                "K_claim",
                "D_execute",
                "B",
                "valid_rate",
                "success_rate",
            ):
                acc[k] += r[k]
            ns += 1
        if ns:
            print(
                f"{model:46}{'AVG':14}{'':>5}{acc['valid_rate'] / ns * 100:>6.0f}{acc['success_rate'] / ns * 100:>6.0f}"
                f"{acc['A_gate'] / ns:>7.3f}{acc['C_format'] / ns:>7.3f}{acc['K_claim'] / ns:>7.3f}"
                f"{acc['D_execute'] / ns:>7.3f}{acc['B'] / ns:>7.3f}"
            )
            print()

    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
        print(f"[wrote] {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
