from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SITE_MOTIF = _REPO_ROOT / "scripts" / "tasks" / "site_motif_trace"
if str(_SITE_MOTIF) not in sys.path:
    sys.path.insert(0, str(_SITE_MOTIF))

from analyzer import analyze
from local_diff import NOT_EXTRACTABLE, build_local_diff

REQUIRED_SECTIONS = (
    "Objective:",
    "Strategy:",
    "Local edits:",
    "Chemical intent:",
    "Preserve:",
    "Checks:",
)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)

_TRIPLE_RE = re.compile(
    r"^\s*\d+\.\s*Site:\s*(?P<site>.+?)\s*\n"
    r"\s*Before:\s*(?P<before>.+?)\s*\n"
    r"\s*After:\s*(?P<after>.+?)\s*\n"
    r"\s*Check:\s*(?P<check>.+?)\s*(?=\n\s*\d+\.\s*Site:|\n\s*Chemical intent:|\Z)",
    re.S | re.M,
)


@dataclass
class ClaimedTriple:
    site: str
    before: str
    after: str
    check: str


@dataclass
class ParsedTrace:
    ok: bool
    think: str
    sections_present: dict[str, bool]
    triples: list[ClaimedTriple] = field(default_factory=list)
    preserve_items: list[str] = field(default_factory=list)
    checks_items: list[str] = field(default_factory=list)
    parse_fail_reason: str = ""


def _section_body(think: str, header: str, next_headers: tuple[str, ...]) -> str:
    start = think.find(header)
    if start < 0:
        return ""
    start += len(header)
    end = len(think)
    for nh in next_headers:
        idx = think.find(nh, start)
        if 0 <= idx < end:
            end = idx
    return think[start:end].strip()


def _bullet_lines(body: str) -> list[str]:
    out: list[str] = []
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("- "):
            out.append(s[2:].strip())
        elif s.startswith("-"):
            out.append(s[1:].strip())
    return [x for x in out if x]


def parse_trace(completion: str) -> ParsedTrace:
    thinks = THINK_RE.findall(completion or "")
    if not thinks:
        return ParsedTrace(
            False,
            "",
            {s: False for s in REQUIRED_SECTIONS},
            parse_fail_reason="no <think> block",
        )
    think = thinks[0]
    present = {s: (s in think) for s in REQUIRED_SECTIONS}

    triples: list[ClaimedTriple] = []
    le_body = _section_body(
        think,
        "Local edits:",
        ("Chemical intent:", "Preserve:", "Checks:"),
    )
    for m in _TRIPLE_RE.finditer(le_body + "\nChemical intent:"):
        triples.append(
            ClaimedTriple(
                site=m.group("site").strip(),
                before=m.group("before").strip(),
                after=m.group("after").strip(),
                check=m.group("check").strip(),
            )
        )

    preserve = _bullet_lines(_section_body(think, "Preserve:", ("Checks:",)))
    checks = _bullet_lines(_section_body(think, "Checks:", ()))

    ok = all(present.values()) and len(triples) >= 1
    reason = ""
    if not ok:
        missing = [s for s, p in present.items() if not p]
        if missing:
            reason = "missing sections: " + ",".join(missing)
        elif not triples:
            reason = "no parseable Local-edit triple"
    return ParsedTrace(ok, think, present, triples, preserve, checks, reason)


def _canon_smiles(smi: str) -> str | None:
    if not smi or smi == NOT_EXTRACTABLE:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _canon_fragment(smi: str) -> str | None:
    if not smi or smi == NOT_EXTRACTABLE:
        return None
    c = _canon_smiles(smi)
    if c is not None:
        return c
    patt = Chem.MolFromSmarts(smi)
    if patt is None:
        return None
    try:
        return Chem.MolToSmarts(patt)
    except Exception:
        return None


def _pair_key(before: str, after: str) -> tuple[str, str] | None:
    b, a = _canon_fragment(before), _canon_fragment(after)
    if b is None or a is None:
        return None
    return (b, a)


try:
    from analyzer import (
        GROUP_REGISTRY,
        chemically_filtered_count,
        count_smarts,
        display_group,
    )

    def _permissive_group_count(mol, group: str) -> int:
        spec = GROUP_REGISTRY.get(group)
        if spec is None:
            return 0
        return count_smarts(mol, spec.count_smarts)

    _DISPLAY_TO_GROUP = {}
    for _g in (
        "benzene_ring",
        "amide",
        "ester",
        "carboxyl",
        "nitrile",
        "nitro",
        "ketone",
        "aldehyde",
        "amine",
        "hydroxyl",
        "sulfone",
        "sulfoxide",
        "thioether",
        "sulfide",
        "F",
        "Cl",
        "Br",
        "I",
    ):
        try:
            _DISPLAY_TO_GROUP[display_group(_g).lower()] = _g
        except Exception:
            pass
except Exception:
    chemically_filtered_count = None
    _permissive_group_count = None
    _DISPLAY_TO_GROUP = {}


@dataclass
class TruthDiff:
    extractable_pairs: list[tuple[str, str]]
    n_not_extractable: int
    n_total_edits: int
    ok: bool


def recompute_truth(s_in: str, s_out: str, task: str, target_claim: Any) -> TruthDiff:
    syn_row = {
        "input_smiles": s_in,
        "target_smiles": s_out,
        "task": task,
        "target_claim": target_claim if isinstance(target_claim, list) else [],
    }
    try:
        diff = analyze(syn_row)
        local = build_local_diff(syn_row, diff)
    except Exception:
        return TruthDiff([], 0, 0, ok=False)
    pairs: list[tuple[str, str]] = []
    n_ne = 0
    for e in local.local_edits:
        if e.before == NOT_EXTRACTABLE or e.after == NOT_EXTRACTABLE:
            n_ne += 1
            continue
        key = _pair_key(e.before, e.after)
        if key is None:
            n_ne += 1
            continue
        pairs.append(key)
    return TruthDiff(pairs, n_ne, len(local.local_edits), ok=True)


def _preserve_pass(items: list[str], s_in: str, s_out: str) -> float | None:
    if chemically_filtered_count is None:
        return None
    in_mol, out_mol = Chem.MolFromSmiles(s_in or ""), Chem.MolFromSmiles(s_out or "")
    if in_mol is None or out_mol is None:
        return 0.0
    checked = held = 0
    for item in items:
        low = item.lower()
        group = next((g for disp, g in _DISPLAY_TO_GROUP.items() if disp in low), None)
        if group is None:
            continue
        checked += 1
        if chemically_filtered_count(in_mol, group) == chemically_filtered_count(
            out_mol, group
        ):
            held += 1
    if checked == 0:
        return None
    return held / checked


_COUNT_DELTA_RE = re.compile(r"(.+?)\s+count\s+(increases|decreases)\s+by\s+1", re.I)


def _checks_pass(items: list[str], s_in: str, s_out: str) -> float | None:
    out_mol = Chem.MolFromSmiles(s_out or "")
    in_mol = Chem.MolFromSmiles(s_in or "")
    checked = held = 0
    for item in items:
        low = item.lower()
        if "valid" in low and "smiles" in low:
            checked += 1
            held += int(out_mol is not None)
            continue
        m = _COUNT_DELTA_RE.search(item)
        if (
            m
            and _permissive_group_count is not None
            and in_mol is not None
            and out_mol is not None
        ):
            disp = m.group(1).strip().lower()
            group = next((g for d, g in _DISPLAY_TO_GROUP.items() if d in disp), None)
            if group is None:
                continue
            checked += 1
            want = 1 if m.group(2).lower() == "increases" else -1
            got = _permissive_group_count(out_mol, group) - _permissive_group_count(
                in_mol, group
            )
            held += int(got == want)
    if checked == 0:
        return None
    return held / checked


@dataclass
class Score:
    C: float
    K: float
    D: float
    parse_ok: bool
    n_claimed: int
    n_claimed_matched: int
    truth_not_extractable: int
    truth_n_edits: int
    edit_precision: float
    edit_recall: float
    edit_f1: float
    preserve_pass: float | None
    checks_pass: float | None
    parse_fail_reason: str = ""

    def as_telemetry(self) -> dict[str, float]:
        return {
            "trace_completeness_C": self.C,
            "claim_chem_correct_K": self.K,
            "say_do_consistent_D": self.D,
            "parse_fail": 0.0 if self.parse_ok else 1.0,
            "local_edits_count": float(self.n_claimed),
            "triples_chem_correct_frac": self.K,
            "edit_precision": self.edit_precision,
            "edit_recall": self.edit_recall,
            "edit_f1": self.edit_f1,
            "rollout_truth_not_extractable": float(self.truth_not_extractable),
        }


def score_completion(
    completion: str,
    s_in: str,
    s_out: str,
    task: str,
    target_claim: Any = None,
    *,
    build_time: bool = False,
) -> Score:
    parsed = parse_trace(completion)
    C = 1.0 if parsed.ok else 0.0

    if not parsed.ok:
        return Score(
            C,
            0.0,
            0.0,
            False,
            0,
            0,
            0,
            0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            parsed.parse_fail_reason,
        )

    truth = recompute_truth(s_in, s_out, task, target_claim)
    truth_pairs = list(truth.extractable_pairs)
    truth_set = set(truth_pairs)

    claimed_keys: list[tuple[str, str] | None] = []
    for t in parsed.triples:
        if build_time and (t.before == NOT_EXTRACTABLE or t.after == NOT_EXTRACTABLE):
            continue
        claimed_keys.append(_pair_key(t.before, t.after))

    n_claimed = len(claimed_keys)
    if n_claimed == 0:
        return Score(
            C,
            float("nan"),
            float("nan"),
            True,
            0,
            0,
            truth.n_not_extractable,
            truth.n_total_edits,
            0.0,
            0.0,
            0.0,
            None,
            None,
            "all-claims-not-extractable",
        )

    matched = sum(1 for k in claimed_keys if k is not None and k in truth_set)

    K = matched / n_claimed

    claimed_set = {k for k in claimed_keys if k is not None}
    inter = len(claimed_set & truth_set)
    precision = inter / len(claimed_set) if claimed_set else 0.0
    recall_denom = len(truth_set) + (0 if build_time else truth.n_not_extractable)
    recall = inter / recall_denom if recall_denom else 0.0
    edit_f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )

    preserve = _preserve_pass(parsed.preserve_items, s_in, s_out)
    checks = _checks_pass(parsed.checks_items, s_in, s_out)
    D = (
        edit_f1
        * (preserve if preserve is not None else 1.0)
        * (checks if checks is not None else 1.0)
    )

    return Score(
        C,
        K,
        D,
        True,
        n_claimed,
        matched,
        truth.n_not_extractable,
        truth.n_total_edits,
        precision,
        recall,
        edit_f1,
        preserve,
        checks,
    )


def _prm_weights():
    import os

    if os.environ.get("PRM_DROP_C") == "1":
        return 0.0, 0.375, 0.625
    return 0.2, 0.3, 0.5


def process_reward_components(score: Score) -> float:
    K = 0.0 if score.K != score.K else score.K
    D = 0.0 if score.D != score.D else score.D
    wC, wK, wD = _prm_weights()
    return wC * score.C + wK * K + wD * D


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else 0.0


def dry_run(input_path: Path, report_path: Path | None, limit: int | None) -> dict:
    Cs: list[float] = []
    Ks: list[float] = []
    Ds: list[float] = []
    ne_edits = 0
    tot_edits = 0
    n = 0
    fail_examples: list[dict] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if limit is not None and n >= limit:
                break
            row = json.loads(line)
            n += 1
            comp = row.get("completion", "")
            ans = ANSWER_RE.findall(comp)
            s_out = ans[0].strip() if ans else row.get("target_smiles", "")
            sc = score_completion(
                comp,
                row.get("input_smiles", ""),
                s_out,
                row.get("task", ""),
                row.get("target_claim", []),
                build_time=True,
            )
            Cs.append(sc.C)
            Ks.append(sc.K)
            Ds.append(sc.D)
            ne_edits += sc.truth_not_extractable
            tot_edits += sc.truth_n_edits
            if (
                sc.C < 1.0
                or (sc.K == sc.K and sc.K < 0.99)
                or (sc.D == sc.D and sc.D < 0.99)
            ) and len(fail_examples) < 15:
                fail_examples.append(
                    {
                        "row_id": row.get("row_id"),
                        "C": sc.C,
                        "K": sc.K,
                        "D": sc.D,
                        "reason": sc.parse_fail_reason,
                        "n_claimed": sc.n_claimed,
                        "matched": sc.n_claimed_matched,
                        "truth_ne": sc.truth_not_extractable,
                    }
                )
    summary = {
        "rows": n,
        "C_mean_all_rows": round(_mean(Cs), 5),
        "K_mean_extractable": round(_mean(Ks), 5),
        "D_mean_extractable": round(_mean(Ds), 5),
        "not_extractable_edit_frac": round(ne_edits / max(1, tot_edits), 5),
        "C_denominator": len(Cs),
        "K_denominator_nonnan": len([x for x in Ks if x == x]),
        "gate_pass": bool(
            _mean(Cs) >= 0.99 and _mean(Ks) >= 0.99 and _mean(Ds) >= 0.99
        ),
        "fail_examples": fail_examples,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Explicit-B process-reward verifier")
    ap.add_argument("--input", required=True, help="build-time Scheme-B jsonl")
    ap.add_argument("--mode", default="dry_run", choices=["dry_run"])
    ap.add_argument("--report", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    summary = dry_run(
        Path(args.input),
        Path(args.report) if args.report else None,
        args.limit,
    )
    printable = {k: v for k, v in summary.items() if k != "fail_examples"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    if summary["fail_examples"]:
        print(f"\n{len(summary['fail_examples'])} sub-0.99 examples (first shown):")
        print(json.dumps(summary["fail_examples"][:5], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
