from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_REPO = Path(__file__).resolve().parents[2]
_TDC = _REPO / "scripts" / "tasks" / "tdc_pairmolgen"
if str(_TDC) not in sys.path:
    sys.path.insert(0, str(_TDC))

import analyzer_tdc as _A
from spec import ADDITIVE_PROP
import template_render as _R

_SECTIONS = (
    "Objective:",
    "Structural evidence:",
    "Property evidence:",
    "Mode decision:",
    "Summary:",
)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)

_RE_SMODE = re.compile(r"structural_mode:\s*([A-Za-z_]+)", re.I)
_RE_MOTIF = re.compile(r"structural_motif_signal:\s*(.+?)\s*;", re.I)
_RE_HA = re.compile(r"net heavy-atom change\s*([+-]?\d+)", re.I)
_RE_REGIME = re.compile(r"property_evidence_regime:\s*([A-Za-z_]+)", re.I)
_RE_MAG = re.compile(r"magnitude_class:\s*([A-Za-z_]+)", re.I)
_RE_ADDED = re.compile(r"\badded\s+(.+?)(?:[;.]|$)", re.I)
_RE_REMOVED = re.compile(r"\bremoved\s+(.+?)(?:[;.]|$)", re.I)
_RE_SUMMARY_VALS = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*->\s*(-?\d+(?:\.\d+)?)\s*\)")
_SECTION_CONCEPTS = (
    "objective",
    "structural",
    "property evidence",
    "mode decision",
    "summary",
)

_TOL = 0.02


def _nan() -> float:
    return float("nan")


def _is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


def _section(think: str, header: str) -> str:
    i = think.find(header)
    if i < 0:
        return ""
    i += len(header)
    end = len(think)
    for h in _SECTIONS:
        if h == header:
            continue
        j = think.find(h, i)
        if 0 <= j < end:
            end = j
    return think[i:end].strip()


def _complete_mol(smi: str) -> bool:
    if not smi or "." in smi:
        return False
    m = Chem.MolFromSmiles(smi)
    return m is not None and m.GetNumHeavyAtoms() >= 1


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(_TOL, _TOL * abs(b))


def _extract_think(completion: str) -> str:
    m = THINK_RE.search(completion or "")
    if m:
        return m.group(1)
    if "</think>" in (completion or ""):
        return completion.split("</think>")[0]
    if "<answer>" in (completion or ""):
        return completion.split("<answer>")[0]
    return completion or ""


def score_completion(completion: str, source: str, pred: str, task: str) -> dict:
    out = {
        "C": 0.0,
        "K": _nan(),
        "D": _nan(),
        "B": _nan(),
        "D_saydo": _nan(),
        "K_mode": _nan(),
        "K_numbers": _nan(),
        "parse_ok": False,
        "answer_valid": False,
    }
    ans = ANSWER_RE.findall(completion or "")
    answer_valid = _complete_mol(pred)
    out["answer_valid"] = answer_valid

    has_think_tag = "<think>" in (completion or "")
    sections_strict = all(s in (completion or "") for s in _SECTIONS)
    single_answer = len(ans) == 1
    out["parse_ok"] = bool(has_think_tag and sections_strict and single_answer)
    out["C"] = (
        1.0
        if (has_think_tag and sections_strict and single_answer and answer_valid)
        else 0.0
    )

    if not answer_valid:
        return out
    facts = _A.build_facts(task, source, pred)
    if facts is None:
        return out

    think = _extract_think(completion)

    k_parts = []
    m_reg = _RE_REGIME.search(think)
    m_mag = _RE_MAG.search(think)
    if m_reg is not None and m_mag is not None:
        ok = (m_reg.group(1).lower() == ADDITIVE_PROP[task]) and (
            m_mag.group(1).lower() == facts.magnitude_class
        )
        out["K_mode"] = 1.0 if ok else 0.0
        k_parts.append(out["K_mode"])
    knum = []
    mv = _RE_SUMMARY_VALS.search(think)
    if mv is not None:
        try:
            s_src, s_tgt = float(mv.group(1)), float(mv.group(2))
            knum.append(
                1.0
                if (
                    _close(s_src, facts.prop_value_source)
                    and _close(s_tgt, facts.prop_value_target)
                )
                else 0.0
            )
        except ValueError:
            pass
    m_ha = _RE_HA.search(think)
    if m_ha is not None:
        knum.append(1.0 if int(m_ha.group(1)) == facts.ha_delta else 0.0)
    if knum:
        out["K_numbers"] = sum(knum) / len(knum)
        k_parts.append(out["K_numbers"])
    out["K"] = (sum(k_parts) / len(k_parts)) if k_parts else _nan()

    d_parts = []
    m_sm = _RE_SMODE.search(think)
    if m_sm is not None:
        d_parts.append(1.0 if m_sm.group(1).lower() == facts.hop_class else 0.0)
    m_mo = _RE_MOTIF.search(think)
    if m_mo is not None:
        gt_motif = _R._structural_motif_signal(facts)
        d_parts.append(
            1.0 if m_mo.group(1).strip().lower() == gt_motif.strip().lower() else 0.0
        )
    gained_human = {_R._human(g) for g in facts.gained_groups}
    lost_human = {_R._human(g) for g in facts.lost_groups}
    claimed, correct = 0, 0
    for rx, truth in ((_RE_ADDED, gained_human), (_RE_REMOVED, lost_human)):
        mm = rx.search(think)
        if mm is None:
            continue
        phrase = mm.group(1).lower()
        for hum in gained_human | lost_human:
            if hum and re.search(r"\b" + re.escape(hum.rstrip("s").lower()), phrase):
                claimed += 1
                if hum in truth:
                    correct += 1
    if claimed:
        d_parts.append(correct / claimed)
    out["D"] = (sum(d_parts) / len(d_parts)) if d_parts else _nan()

    if not _is_nan(out["K"]) and not _is_nan(out["D"]):
        out["B"] = out["C"] * out["K"] * out["D"]
    out["D_saydo"] = 1.0 if facts.signed_delta > 0 else 0.0
    return out


def scan_file(path: Path, task: str | None) -> dict:
    recs = json.load(open(path))
    if task is None:
        m = re.search(r"predictions_([a-z0-9]+)\.json$", path.name)
        task = m.group(1) if m else "unknown"
    agg = defaultdict(float)
    cnt = defaultdict(int)
    n = 0
    n_raw = 0
    n_valid = 0
    for r in recs:
        comp = r.get("raw_output")
        if comp is None:
            continue
        n_raw += 1
        sc = score_completion(
            comp, r.get("source_smiles", ""), r.get("pred_smiles", ""), task
        )
        n += 1
        if sc["answer_valid"]:
            n_valid += 1
        agg["C"] += sc["C"]
        cnt["C"] += 1
        for k in ("K", "K_mode", "K_numbers", "D", "B", "D_saydo"):
            if not _is_nan(sc[k]):
                agg[k] += sc[k]
                cnt[k] += 1
    out = {
        "task": task,
        "n_records": len(recs),
        "n_with_raw": n_raw,
        "n_scored": n,
        "valid_answer_rate": (n_valid / n if n else 0.0),
    }
    for k in ("C", "K", "K_mode", "K_numbers", "D", "B", "D_saydo"):
        out[k] = (agg[k] / cnt[k]) if cnt[k] else None
        out[k + "_n"] = cnt[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "preds", nargs="+", type=Path, help="predictions_<task>.json (with raw_output)"
    )
    ap.add_argument(
        "--task", default=None, help="override task (else inferred from filename)"
    )
    ap.add_argument("--label", default=None, help="label for this group of files")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results = {}
    for p in args.preds:
        res = scan_file(p, args.task)
        key = str(p)
        results[key] = res
        lab = args.label or ""
        print(
            f"[{lab}] {p.parent.parent.name}/{p.name}  task={res['task']}  "
            f"n={res['n_scored']} validAns={res['valid_answer_rate']:.3f} | "
            f"C={res['C']:.4f} K={res['K']:.4f} D={res['D']:.4f} "
            f"B={res['B']:.4f} | D_saydo={res['D_saydo']:.4f}"
        )
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
