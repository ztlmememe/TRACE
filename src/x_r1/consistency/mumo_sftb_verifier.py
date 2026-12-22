from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import List

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_SITE_MOTIF = os.path.join(_REPO_ROOT, "scripts", "tasks", "site_motif_trace")
if _SITE_MOTIF not in sys.path:
    sys.path.insert(0, _SITE_MOTIF)
try:
    from analyzer import group_counts, display_group, chemically_filtered_count
except Exception:
    group_counts = display_group = chemically_filtered_count = None

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
MIN_ANSWER_HA = 8
MIN_COPYABLE_HA = 4
COLLAPSE_HA_RATIO = 0.30
COLLAPSE_TANIMOTO = 0.15

REQUIRED_SECTIONS = (
    "Objective:",
    "Strategy:",
    "Structural evidence:",
    "Property evidence:",
    "Local / net change:",
    "Preserve:",
    "Checks:",
)

_BANNED_RE = re.compile(
    r"\binference-checked\b|\btrain-audit\b|\bevaluator\b|\breward|\bprm\b|\borm\b|"
    r"\bverifier\b|\badvantage\b|\brollout\b|\bprocess reward\b|\boutcome reward\b",
    re.I,
)

_PROP_ALIASES = {
    "bbbp": ["bbbp", "bbb permeab", "blood-brain", "brain permeab"],
    "drd2": ["drd2", "dopamine d2", "d2 receptor"],
    "plogp": [
        "plogp",
        "penalized logp",
        "penalized octanol",
        "octanol-water partition",
    ],
    "qed": ["qed", "drug-lik", "quantitative estimate"],
}
_DIR_WORDS = {
    "increase": ["increase", "raise", "higher", "improve", "boost", "↑"],
    "decrease": ["decrease", "lower", "reduce", "↓"],
}
_SMILESISH = re.compile(r"[0-9]|[cnops]|\[")
_TOKEN = re.compile(r"[^\s,;:()]+")
_COUNT_DELTA = re.compile(r"(.+?)\s+count\s+(increases|decreases)\s+by\s+1", re.I)


def _norm(s):
    return (s or "").lower()


def _canon_prop(text):
    t = _norm(text)
    for p, al in _PROP_ALIASES.items():
        if any(a in t for a in al):
            return p
    return None


def _dir_of(text):
    t = _norm(text)
    for d, ws in _DIR_WORDS.items():
        if any(w in t for w in ws):
            return d
    return None


def _display_to_group():
    m = {}
    if display_group is None:
        return m
    for g in (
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
            m[display_group(g).lower()] = g
        except Exception:
            pass
    return m


_DISP2GROUP = _display_to_group()


def _section(think, header, nexts):
    i = think.find(header)
    if i < 0:
        return ""
    i += len(header)
    end = len(think)
    for nh in nexts:
        j = think.find(nh, i)
        if 0 <= j < end:
            end = j
    return think[i:end].strip()


def _prop_directions_in_text(text):
    out = {}
    for m in re.finditer(
        r"(increase|decrease|raise|lower|reduce|improve|boost)\s+([^,;.]+)", text, re.I
    ):
        p = _canon_prop(m.group(2))
        if p and p not in out:
            out[p] = _dir_of(m.group(1))
    return out


def parse_requested(prompt, subtask):
    txt = prompt
    if isinstance(prompt, list):
        txt = " ".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    txt = str(txt or "")
    req = {}
    if subtask:
        for p in re.split(r"[+,]", subtask):
            p = p.strip().lower()
            if p in _PROP_ALIASES:
                req[p] = "increase"
    for m in re.finditer(
        r"(increase|decrease|raise|lower|reduce)\s+([^,.;]+)", txt, re.I
    ):
        p = _canon_prop(m.group(2))
        if p:
            req[p] = _dir_of(m.group(1)) or "increase"
    return req


def _mol(s):
    return Chem.MolFromSmiles(s) if s else None


def _recompute_group_delta(s_in, s_out):
    a, b = _mol(s_in), _mol(s_out)
    if a is None or b is None or group_counts is None:
        return None
    ca, cb = group_counts(a), group_counts(b)
    keys = set(ca) | set(cb)
    return {k: cb.get(k, 0) - ca.get(k, 0) for k in keys}


@dataclass
class SftbScore:
    B: float
    A_gate: float
    C_format: float
    K_claim: float
    D_execute: float
    k_target: float = 0.0
    k_prop_dir: float = 0.0
    k_struct: float = 0.0
    d_group: float = 0.0
    d_preserve: float = 0.0
    gate_reasons: List[str] = field(default_factory=list)
    n_requested: int = 0


def _fp(mol):
    return (
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) if mol is not None else None
    )


def _a_gate(completion, think, answer, s_in):
    reasons = []
    if len(_THINK.findall(completion)) != 1 or len(_ANSWER.findall(completion)) != 1:
        reasons.append("not exactly one think+answer")
    m = _mol(answer)
    a = _mol(s_in)
    ans_canon = None
    if m is None:
        reasons.append("answer not a valid molecule")
    else:
        ans_ha = m.GetNumHeavyAtoms()
        ans_canon = Chem.MolToSmiles(m)
        if a is not None:
            in_ha = a.GetNumHeavyAtoms()
            if ans_ha < COLLAPSE_HA_RATIO * in_ha:
                reasons.append(
                    f"fragment collapse: answer {ans_ha} HA < "
                    f"{COLLAPSE_HA_RATIO:.0%} of input {in_ha} HA"
                )
            else:
                fa, fb = _fp(a), _fp(m)
                if (
                    fa is not None
                    and fb is not None
                    and DataStructs.TanimotoSimilarity(fa, fb) < COLLAPSE_TANIMOTO
                ):
                    reasons.append(
                        f"fragment collapse: Tanimoto(input, answer) < "
                        f"{COLLAPSE_TANIMOTO}"
                    )
        elif ans_ha < MIN_ANSWER_HA:
            reasons.append(f"answer too small ({ans_ha} HA) — fragment collapse")
    copy_hits = 0
    for line in think.splitlines():
        for tok in _TOKEN.findall(line):
            if len(tok) < 2 or not _SMILESISH.search(tok):
                continue
            mm = Chem.MolFromSmiles(tok)
            if mm is None or mm.GetNumHeavyAtoms() < MIN_COPYABLE_HA:
                continue
            if ans_canon is not None and Chem.MolToSmiles(mm) == ans_canon:
                reasons.append("answer equals a copyable fragment in think")
            elif tok != answer:
                copy_hits += 1
    if copy_hits:
        reasons.append(f"{copy_hits} copyable fragment SMILES in think")
    banned = sorted(set(mb.group(0).lower() for mb in _BANNED_RE.finditer(think)))
    if banned:
        reasons.append("banned terms: " + ",".join(banned))
    pe = _section(think, "Property evidence:", ("Local / net change:", "Preserve:"))
    if re.search(r"[+-]\s*\d", pe):
        reasons.append("numeric property delta in Property evidence (unverifiable)")
    return (1.0 if not reasons else 0.0), reasons


def _c_format(think):
    present = sum(1 for s in REQUIRED_SECTIONS if s in think)
    return present / len(REQUIRED_SECTIONS)


def _k_claim(think, requested, recomputed):
    obj = _section(think, "Objective:", ("Strategy:",))
    obj_dirs = _prop_directions_in_text(obj)
    n = max(1, len(requested))
    hit = sum(1 for p, d in requested.items() if obj_dirs.get(p) == d)
    k_target = hit / n

    pe = _section(think, "Property evidence:", ("Local / net change:", "Preserve:"))
    pdir_hit = pdir_tot = 0
    for p, d in requested.items():
        for line_seg in re.split(r"[;\n]", pe):
            if any(a in _norm(line_seg) for a in _PROP_ALIASES.get(p, [])):
                pdir_tot += 1
                mnum = re.search(r"([+-]\d*\.?\d+)", line_seg)
                claimed = (
                    "increase"
                    if (mnum and float(mnum.group(1)) > 0)
                    else "decrease"
                    if (mnum and float(mnum.group(1)) < 0)
                    else _dir_of(line_seg)
                )
                if claimed == d:
                    pdir_hit += 1
                break
    k_prop_dir = (pdir_hit / pdir_tot) if pdir_tot else 1.0

    k_struct = _claimed_group_consistency(think, recomputed)

    subs = [k_target, k_prop_dir, k_struct]
    return sum(subs) / len(subs), (k_target, k_prop_dir, k_struct)


def _group_in_text(text):
    low = _norm(text)
    best = None
    for disp, g in _DISP2GROUP.items():
        if disp in low and (best is None or len(disp) > best[0]):
            best = (len(disp), g)
    return best[1] if best else None


def _parse_claimed_group_deltas(think):
    claimed = {}
    net = ""
    for m in re.finditer(r"net structural change:\s*(.+)", think, re.I):
        net += m.group(1) + "; "
    for part in re.split(r"[;\n]", net):
        mm = re.match(r"\s*(.+?)\s+([+-]\d+)\s*$", part.strip())
        if mm:
            g = _group_in_text(mm.group(1))
            if g:
                claimed[g] = int(mm.group(2))
    for m in _COUNT_DELTA.finditer(think):
        g = _group_in_text(m.group(1))
        if g:
            claimed[g] = 1 if m.group(2).lower() == "increases" else -1
    return claimed


def _claimed_group_consistency(think, recomputed):
    if recomputed is None:
        return 0.0
    claimed = _parse_claimed_group_deltas(think)
    if not claimed:
        return 1.0
    ok = sum(1 for g, d in claimed.items() if recomputed.get(g, 0) == d)
    return ok / len(claimed)


def _d_execute(think, s_in, s_out):
    a, b = _mol(s_in), _mol(s_out)
    recomputed = _recompute_group_delta(s_in, s_out)
    dg_ok = dg_tot = 0
    for m in _COUNT_DELTA.finditer(think):
        g = _group_in_text(m.group(1))
        if g is None or recomputed is None:
            continue
        dg_tot += 1
        want = 1 if m.group(2).lower() == "increases" else -1
        if recomputed.get(g, 0) == want:
            dg_ok += 1
    d_group = (dg_ok / dg_tot) if dg_tot else 1.0

    pres = _section(think, "Preserve:", ("Checks:",))
    dp_ok = dp_tot = 0
    if a is not None and b is not None and chemically_filtered_count is not None:
        for item in pres.splitlines():
            low = _norm(item)
            g = next((grp for disp, grp in _DISP2GROUP.items() if disp in low), None)
            if g is None:
                continue
            dp_tot += 1
            if chemically_filtered_count(a, g) == chemically_filtered_count(b, g):
                dp_ok += 1
    d_preserve = (dp_ok / dp_tot) if dp_tot else 1.0

    subs = [d_group, d_preserve]
    return sum(subs) / len(subs), (d_group, d_preserve)


def score_completion_sftb(
    completion, s_in, s_out, prompt=None, subtask=None
) -> SftbScore:
    thinks = _THINK.findall(completion or "")
    answers = _ANSWER.findall(completion or "")
    think = thinks[0] if thinks else ""
    answer = (answers[0].strip() if answers else (s_out or "")).strip()

    A, reasons = _a_gate(completion or "", think, answer, s_in)
    C = _c_format(think)
    requested = parse_requested(prompt, subtask)
    recomputed = _recompute_group_delta(s_in, answer)
    K, (kt, kp, ks) = _k_claim(think, requested, recomputed)
    D, (dg, dp) = _d_execute(think, s_in, answer)

    B = A * C * (0.5 * K + 0.5 * D)
    if B != B:
        B = 0.0
    return SftbScore(
        B=float(B),
        A_gate=float(A),
        C_format=float(C),
        K_claim=float(K),
        D_execute=float(D),
        k_target=kt,
        k_prop_dir=kp,
        k_struct=ks,
        d_group=dg,
        d_preserve=dp,
        gate_reasons=reasons,
        n_requested=len(requested),
    )


def process_reward_components(score: SftbScore) -> float:
    return float(score.B)
