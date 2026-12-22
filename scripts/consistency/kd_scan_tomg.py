from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src" / "x_r1"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from consistency.explicit_b_verifier import score_completion
from consistency.structure_verifier import score_structure

MOLOPT_BENCH = "MolOpt"
STRUCT_BENCH = "MolEdit"


def _nz(x: float) -> float:
    return 0.0 if (x is None or x != x) else float(x)


def _is_nan(x: float) -> bool:
    return x is None or x != x


def family_of(path: Path) -> str:
    bench = path.parent.name
    if bench == MOLOPT_BENCH:
        return "molopt"
    if bench == STRUCT_BENCH:
        return "structure"
    raise ValueError(f"cannot infer family (bench={bench!r}) from {path}")


def model_of(path: Path) -> str:
    return path.parents[2].name


def subtask_of(path: Path) -> str:
    return path.name.replace("_raw.jsonl", "").replace(".jsonl", "")


def iter_rows(path: Path, limit: int | None):
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if limit and n >= limit:
                return


def scan_file(path: Path, limit: int | None) -> dict[str, Any]:
    fam = family_of(path)
    agg = defaultdict(float)
    n = 0
    n_knan = 0
    n_valid_sout = 0
    for row in iter_rows(path, limit):
        comp = row.get("raw_output", "") or ""
        s_in = row.get("input_smiles", "") or ""
        s_out = row.get("smiles", "") or ""
        if s_out:
            n_valid_sout += 1
        if fam == "molopt":
            sc = score_completion(
                comp, s_in, s_out, "molopt", target_claim=None, build_time=False
            )
            C, K, D = sc.C, sc.K, sc.D
            if _is_nan(K):
                n_knan += 1
            C, K, D = _nz(C), _nz(K), _nz(D)
            B = C * K * D
            agg["C"] += C
            agg["K"] += K
            agg["D"] += D
            agg["B"] += B
        else:
            ss = score_structure(comp, row.get("prompt"), s_in, s_out)
            C, K = _nz(ss.C), _nz(ss.K)
            Dop, Dpr = _nz(ss.D_op), _nz(ss.D_preserve)
            D = Dop * Dpr
            agg["C"] += C
            agg["K"] += K
            agg["D_op"] += Dop
            agg["D_preserve"] += Dpr
            agg["D"] += D
            agg["B_weighted"] += _nz(ss.B_weighted())
            agg["B_strict"] += _nz(ss.B_strict())
        n += 1
    out = {
        "n": n,
        "family": fam,
        "K_nan_rate": (n_knan / n if n else 0.0),
        "valid_sout_rate": (n_valid_sout / n if n else 0.0),
    }
    for k, v in agg.items():
        out[k] = v / n if n else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_jsonl", nargs="+", type=Path)
    ap.add_argument(
        "--limit", type=int, default=None, help="rows per file (smoke); default all"
    )
    ap.add_argument("--out", type=Path, default=None, help="write JSON results")
    args = ap.parse_args()

    results: dict[str, dict[str, dict]] = defaultdict(dict)
    for p in args.raw_jsonl:
        if not p.exists():
            print(f"[skip] missing {p}", file=sys.stderr)
            continue
        r = scan_file(p, args.limit)
        results[model_of(p)][subtask_of(p)] = r
        print(
            f"[done] {model_of(p)}/{subtask_of(p)} n={r['n']} fam={r['family']}",
            file=sys.stderr,
        )

    groups = []
    for model in sorted(results):
        byf = defaultdict(dict)
        for st, r in results[model].items():
            byf[r["family"]][st] = r
        for fam in sorted(byf):
            groups.append((model, fam, byf[fam]))
    for model, fam, subs in groups:
        print(f"\n=== {model}  ({fam}) ===")
        if fam == "molopt":
            hdr = f"{'subtask':<14}{'n':>6}{'C':>8}{'K':>8}{'D':>8}{'B':>8}{'Knan%':>8}"
            print(hdr)
            acc = defaultdict(float)
            ns = 0
            for st in sorted(subs):
                r = subs[st]
                print(
                    f"{st:<14}{r['n']:>6}{r['C']:>8.3f}{r['K']:>8.3f}"
                    f"{r['D']:>8.3f}{r['B']:>8.3f}{r['K_nan_rate'] * 100:>8.1f}"
                )
                for k in ("C", "K", "D", "B"):
                    acc[k] += r[k]
                ns += 1
            if ns:
                print(
                    f"{'AVG':<14}{'':>6}{acc['C'] / ns:>8.3f}{acc['K'] / ns:>8.3f}"
                    f"{acc['D'] / ns:>8.3f}{acc['B'] / ns:>8.3f}"
                )
        else:
            hdr = (
                f"{'subtask':<14}{'n':>6}{'C':>8}{'K':>8}{'D_op':>8}"
                f"{'D_pres':>8}{'D':>8}{'Bw':>8}{'Bs':>8}"
            )
            print(hdr)
            acc = defaultdict(float)
            ns = 0
            for st in sorted(subs):
                r = subs[st]
                print(
                    f"{st:<14}{r['n']:>6}{r['C']:>8.3f}{r['K']:>8.3f}"
                    f"{r['D_op']:>8.3f}{r['D_preserve']:>8.3f}{r['D']:>8.3f}"
                    f"{r['B_weighted']:>8.3f}{r['B_strict']:>8.3f}"
                )
                for k in (
                    "C",
                    "K",
                    "D_op",
                    "D_preserve",
                    "D",
                    "B_weighted",
                    "B_strict",
                ):
                    acc[k] += r[k]
                ns += 1
            if ns:
                print(
                    f"{'AVG':<14}{'':>6}{acc['C'] / ns:>8.3f}{acc['K'] / ns:>8.3f}"
                    f"{acc['D_op'] / ns:>8.3f}{acc['D_preserve'] / ns:>8.3f}"
                    f"{acc['D'] / ns:>8.3f}{acc['B_weighted'] / ns:>8.3f}"
                    f"{acc['B_strict'] / ns:>8.3f}"
                )

    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\n[wrote] {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
