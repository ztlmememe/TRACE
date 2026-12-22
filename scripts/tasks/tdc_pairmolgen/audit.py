from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import spec

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ANS = re.compile(r"<answer>(.*?)</answer>", re.S)
_OPS = re.compile(
    r"\bOps:|add_atom|remove_atom|form_bond|modify_bond|break_bond\b", re.I
)
_LOCALDIFF = re.compile(r"\bLocal edits:|\bSite:|\bBefore:|\bAfter:", re.I)
_SECTIONS = (
    "Objective:",
    "Source structural facts:",
    "Target structural facts:",
    "Property evidence:",
    "Summary:",
)
_SECTIONS_SFTB_EXTRA = ("Checks:",)
_NO_LOCAL_FRAGMENT_CLAUSE = "no local before/after fragment edit is claimed"
_ORACLE_SENTINEL = "whole-molecule pharmacophore property"
_ADDITIVE_SENTINEL = "confirms the direction"


def _is_sftb(row: dict) -> bool:
    return str(row.get("trace_variant", "")).startswith("tdc_sftb")


def _canon(s: str) -> str | None:
    m = Chem.MolFromSmiles(s or "")
    return Chem.MolToSmiles(m) if m is not None else None


def audit_row(row: dict) -> dict:
    comp = row["completion"]
    think = _THINK.findall(comp)
    ans = _ANS.findall(comp)
    think_body = think[0] if think else ""
    mode = spec.ADDITIVE_PROP[row["task"]]

    ans_ok = bool(ans) and _canon(ans[0].strip()) == _canon(row["target_smiles"])
    required = _SECTIONS + (_SECTIONS_SFTB_EXTRA if _is_sftb(row) else ())
    sections_ok = all(s in comp for s in required)
    chain_sign_ok = float(row["signed_delta"]) > 0
    if mode == "oracle":
        mode_ok = _ORACLE_SENTINEL in comp
    else:
        mode_ok = (_ADDITIVE_SENTINEL in comp) and (_ORACLE_SENTINEL not in comp)

    flags = {
        "answer_canonical_equal": ans_ok,
        "single_think_answer": len(think) == 1 and len(ans) == 1,
        "ops_clean": not bool(_OPS.search(think_body)),
        "all_sections_present": sections_ok,
        "chain_verify_delta_positive": chain_sign_ok,
        "property_evidence_mode_ok": mode_ok,
    }
    if _is_sftb(row):
        flags["no_local_fragment"] = (
            not bool(_LOCALDIFF.search(think_body))
            and _NO_LOCAL_FRAGMENT_CLAUSE in comp
        )
    flags["ok"] = all(flags.values())
    return flags


_FALLBACK_SENTINELS = (
    "scaffold-level redesign shifts the molecule toward higher",
    "rebalances size, lipophilicity and alert load",
)


def _distinct_groups(r: dict) -> int:
    return len(r.get("gained_groups") or {}) + len(r.get("lost_groups") or {})


def _g(r: dict, key: str, default=None):
    if key in r and r[key] is not None:
        return r[key]
    facts = r.get("facts") or {}
    return facts.get(key, default)


def _tier15_row(r: dict) -> dict:
    comp = r["completion"]
    ev = (
        comp.split("Property evidence:")[1].split("Summary:")[0]
        if "Property evidence:" in comp
        else ""
    )
    out = {}
    out["is_fallback"] = any(s in comp for s in _FALLBACK_SENTINELS)
    if r["task"] == "drd2":
        st = _g(r, "pharmacophore_status")
        says_retain = "retains the" in comp and "D2 pharmacophore" in comp
        says_formed = "introduces the" in comp and "D2 pharmacophore" in comp
        out["pharm_claim_violation"] = (says_retain and st != "retained") or (
            says_formed and st != "formed"
        )
        out["pharm_status"] = st
        if st == "lost":
            out["lost_row"] = True
            out["lost_stated"] = "is not retained" in comp
    if r["task"] == "logp":
        if _g(r, "charge_change_mode") in ("removal", "mixed"):
            out["charged_removal_row"] = True
            out["charged_removal_named"] = "fragment (" in comp and (
                "anionic fragment" in comp or "cationic fragment" in comp
            )
        fc_s = _g(r, "formal_charge_source")
        fc_t = _g(r, "formal_charge_target")
        if fc_s is not None and fc_t is not None and fc_s < 0 and abs(fc_t) < abs(fc_s):
            out["anion_row"] = True
            out["anion_clause_present"] = ("anionic" in ev) and (
                "the cationic fragment" not in ev
            )
        from spec import LOGP_GROUP_DIRECTION as _LD

        gained = _g(r, "gained_groups", {}) or {}
        lost = _g(r, "lost_groups", {}) or {}
        opposing = any(_LD.get(g, 0) == -1 for g in gained) or any(
            _LD.get(g, 0) == +1 for g in lost
        )
        if opposing:
            out["opposing_row"] = True
            out["opposing_acknowledged"] = "opposing changes" in ev
        dg = _distinct_groups(r)
        has_disclaimer = "functional-group accounting is partial" in comp
        n3a = abs(int(_g(r, "ha_delta", 0))) >= 10 and dg <= 2
        n3b = (
            float(_g(r, "signed_delta", 0.0)) >= 4.0
            and dg <= 2
            and int(_g(r, "formal_charge_delta", 0)) == 0
        )
        if n3a:
            out["n3a_row"] = True
            out["n3a_disclaimer"] = has_disclaimer
        if n3b:
            out["n3b_row"] = True
            out["n3b_disclaimer"] = has_disclaimer
        if n3a or n3b:
            out["n3_row"] = True
            out["n3_disclaimer"] = has_disclaimer
    if r["task"] == "qed":
        improved = set(_g(r, "qed_desirability_improved", ()) or ())
        improves_seg = ev.split("at some cost to")[0]
        cited = set()
        for c, human in (
            ("MW", "molecular weight"),
            ("ALOGP", "ALogP lipophilicity"),
            ("AROM", "aromatic ring count"),
            ("ALERTS", "structural-alert count"),
        ):
            if "improves its" in improves_seg and human in improves_seg:
                cited.add(c)
        out["qed_component_honesty_violation"] = bool(cited - improved)
        comps = _g(r, "qed_components", {}) or {}
        big_drop = any(
            (not v.get("d_improved"))
            and (v.get("d_source", 0.0) - v.get("d_target", 0.0)) > 0.2
            for v in comps.values()
        )
        if big_drop:
            out["n5_row"] = True
            out["n5_tradeoff_present"] = "at some cost to" in comp
    return out


def audit_trace_rows(rows: list[dict], task: str) -> dict:
    counter = Counter()
    failures = []
    hop = Counter()
    mag = Counter()
    t15 = Counter()
    pharm_hist = Counter()
    n_charged_removal = 0
    n_opp = n_anion = n_n3 = n_n5 = n_lost = 0
    n_n3a = n_n3b = 0
    for r in rows:
        f = audit_row(r)
        for k, v in f.items():
            counter[k] += int(v)
        hop[r["hop_class"]] += 1
        mag[r["magnitude_class"]] += 1
        g = _tier15_row(r)
        t15["fallback"] += int(g.get("is_fallback", False))
        if task == "drd2":
            t15["pharm_claim_violation"] += int(g.get("pharm_claim_violation", False))
            pharm_hist[g.get("pharm_status")] += 1
            if g.get("lost_row"):
                n_lost += 1
                t15["n6_lost_not_stated"] += int(not g.get("lost_stated", False))
        if task == "logp":
            if g.get("charged_removal_row"):
                n_charged_removal += 1
                t15["charged_removal_named"] += int(
                    g.get("charged_removal_named", False)
                )
            if g.get("opposing_row"):
                n_opp += 1
                t15["n1_opposing_not_ack"] += int(
                    not g.get("opposing_acknowledged", False)
                )
            if g.get("anion_row"):
                n_anion += 1
                t15["n2_anion_clause_missing"] += int(
                    not g.get("anion_clause_present", False)
                )
            if g.get("n3_row"):
                n_n3 += 1
                t15["n3_disclaimer_missing"] += int(not g.get("n3_disclaimer", False))
            if g.get("n3a_row"):
                n_n3a += 1
                t15["n3a_disclaimer_missing"] += int(not g.get("n3a_disclaimer", False))
            if g.get("n3b_row"):
                n_n3b += 1
                t15["n3b_disclaimer_missing"] += int(not g.get("n3b_disclaimer", False))
        if task == "qed":
            t15["qed_component_honesty_violation"] += int(
                g.get("qed_component_honesty_violation", False)
            )
            if g.get("n5_row"):
                n_n5 += 1
                t15["n5_tradeoff_missing"] += int(
                    not g.get("n5_tradeoff_present", False)
                )
        if not f["ok"] and len(failures) < 15:
            failures.append({"row_id": r["row_id"], "flags": f})
    n = len(rows)
    mode = spec.ADDITIVE_PROP[task]
    is_sftb = bool(rows) and _is_sftb(rows[0])
    tier15 = {
        "property_evidence_mode": mode,
        "fallback_rate": f"{t15['fallback']}/{n} = {100 * t15['fallback'] / max(n, 1):.1f}%",
    }
    if is_sftb:
        tier15["a_no_local_fragment_pass"] = counter["no_local_fragment"]
        tier15["a_no_local_fragment_violations"] = n - counter["no_local_fragment"]
    if task == "drd2":
        tier15["pharmacophore_claim_violations"] = t15["pharm_claim_violation"]
        tier15["pharmacophore_status_hist"] = dict(pharm_hist)
        tier15["none_rate"] = (
            f"{pharm_hist.get('none', 0) + pharm_hist.get('lost', 0)}/{n} = "
            f"{100 * (pharm_hist.get('none', 0) + pharm_hist.get('lost', 0)) / max(n, 1):.1f}%"
        )
        tier15["n6_lost_rows"] = n_lost
        tier15["n6_lost_not_stated"] = t15["n6_lost_not_stated"]
    if task == "logp":
        tier15["charged_removal_rows"] = n_charged_removal
        tier15["charged_removal_named"] = t15["charged_removal_named"]
        tier15["charged_fragment_coverage"] = (
            f"{t15['charged_removal_named']}/{n_charged_removal} = "
            f"{100 * t15['charged_removal_named'] / max(n_charged_removal, 1):.1f}%"
        )
        tier15["n1_opposing_rows"] = n_opp
        tier15["n1_opposing_not_acknowledged"] = t15["n1_opposing_not_ack"]
        tier15["n2_anion_rows"] = n_anion
        tier15["n2_anion_clause_missing"] = t15["n2_anion_clause_missing"]
        tier15["n3a_rows"] = n_n3a
        tier15["n3a_disclaimer_missing"] = t15["n3a_disclaimer_missing"]
        tier15["n3b_rows"] = n_n3b
        tier15["n3b_disclaimer_missing"] = t15["n3b_disclaimer_missing"]
        tier15["n3_union_rows"] = n_n3
        tier15["n3_disclaimer_missing"] = t15["n3_disclaimer_missing"]
    if task == "qed":
        tier15["qed_component_honesty_violations"] = t15[
            "qed_component_honesty_violation"
        ]
        tier15["n5_rows"] = n_n5
        tier15["n5_tradeoff_missing"] = t15["n5_tradeoff_missing"]
    pass_keys = [
        "answer_canonical_equal",
        "single_think_answer",
        "ops_clean",
        "all_sections_present",
        "chain_verify_delta_positive",
        "property_evidence_mode_ok",
    ]
    if is_sftb:
        pass_keys.append("no_local_fragment")
    pass_keys.append("ok")
    return {
        "task": task,
        "n": n,
        "pass": {k: counter[k] for k in pass_keys},
        "tier_1_5": tier15,
        "hop_class": dict(hop),
        "magnitude_class": dict(mag),
        "sec_verifier_status": spec.SEC_VERIFIER_STATUS,
        "failures": failures,
    }


if __name__ == "__main__":
    import json

    path = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "unknown"
    rows = [json.loads(l) for l in open(path) if l.strip()]
    print(json.dumps(audit_trace_rows(rows, task), ensure_ascii=False, indent=2))
