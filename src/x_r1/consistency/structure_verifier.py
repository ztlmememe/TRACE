from __future__ import annotations

import re
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator

from rewards import mol_prop

RDLogger.DisableLog("rdApp.*")

MIN_SCAFFOLD_SIM = 0.4
MIN_HEAVY_RETENTION = 0.65
MIN_OUTPUT_HEAVY = 4
HEAVY_DELTA_TOL = 2

_ADD, _DEL, _SUB = "add", "remove", "substitute"
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@dataclass
class SScore:
    C: float
    K: float
    D_op: float
    D_preserve: float
    parse_ok: bool
    op: str | None = None
    reason: str = ""

    @property
    def D(self) -> float:
        return self.D_op * self.D_preserve

    def B_strict(self) -> float:
        return self.C * self.K * self.D_op * self.D_preserve

    def B_weighted(self) -> float:
        return self.C * self.K * (0.6 * self.D_op + 0.4 * self.D_preserve)


def _mol(s):
    return Chem.MolFromSmiles(s) if s else None


def _count(smile, group):
    if not smile or not group:
        return None
    try:
        return mol_prop(smile, f"num_{group}")
    except Exception:
        return None


def _sim(a, b):
    ma, mb = _mol(a), _mol(b)
    if ma is None or mb is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(
        _GEN.GetFingerprint(ma), _GEN.GetFingerprint(mb)
    )


def _heavy(s):
    m = _mol(s)
    return m.GetNumHeavyAtoms() if m is not None else 0


def parse_prompt_edit(prompt) -> dict:
    txt = (
        prompt
        if isinstance(prompt, str)
        else " ".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
        if isinstance(prompt, list)
        else str(prompt)
    )
    op = re.search(r"operation:\s*(add|remove|substitute)", txt, re.I)
    src = re.search(r"source group:\s*([A-Za-z0-9_]+)", txt, re.I)
    tgt = re.search(r"target group:\s*([A-Za-z0-9_]+)", txt, re.I)
    return {
        "op": op.group(1).lower() if op else None,
        "removed": src.group(1).lower() if src else None,
        "added": tgt.group(1).lower() if tgt else None,
    }


def _norm(g):
    return g.replace("_", " ").strip().lower() if g else g


_OBJ_VERB = {
    "add": _ADD,
    "remove": _DEL,
    "delete": _DEL,
    "replace": _SUB,
    "substitute": _SUB,
}


def parse_trace(completion) -> dict:
    m = re.search(r"<think>(.*?)</think>", completion, re.S)
    think = m.group(1) if m else ""
    sections_ok = (
        bool(think)
        and all(
            re.search(p, think, re.I)
            for p in (r"objective\s*:", r"preserve\s*:", r"check")
        )
        and re.search(r"before\s*:|local edit", think, re.I) is not None
    )
    obj = re.search(r"objective\s*:\s*([^\n]+)", think, re.I)
    obj_txt = obj.group(1).strip().lower() if obj else ""
    claimed_op = None
    for verb, canon in _OBJ_VERB.items():
        if obj_txt.startswith(verb) or f" {verb} " in f" {obj_txt}":
            claimed_op = canon
            break
    dh = re.search(r"heavy-?atom change\s*([+-]?\d+)", think, re.I)
    expected_dheavy = int(dh.group(1)) if dh else None
    pres = re.search(r"preserve\s*:(.*?)(?:checks\s*:|</think>|$)", think, re.I | re.S)
    preserve_txt = pres.group(1).lower() if pres else ""
    return {
        "parse_ok": bool(sections_ok),
        "claimed_op": claimed_op,
        "obj_txt": obj_txt,
        "expected_dheavy": expected_dheavy,
        "preserve_txt": preserve_txt,
    }


def score_structure(completion, prompt, s_in, s_out) -> SScore:
    pe = parse_prompt_edit(prompt)
    tr = parse_trace(completion)
    C = 1.0 if tr["parse_ok"] else 0.0
    if not tr["parse_ok"] or pe["op"] is None:
        return SScore(C, 0.0, 0.0, 0.0, False, pe["op"], "parse_fail")

    op = pe["op"]
    op_match = tr["claimed_op"] == op
    tgt_groups = [g for g in (pe["removed"], pe["added"]) if g]
    tgt_in_claim = all(_norm(g) in tr["obj_txt"] for g in tgt_groups)
    K = 1.0 if (op_match and tgt_in_claim) else 0.0

    D_op = _structure_op_success(s_in, s_out, pe["removed"], pe["added"], op)

    D_preserve = _preservation_success(s_in, s_out, pe, tr)

    return SScore(
        C,
        K,
        D_op,
        D_preserve,
        True,
        op,
        f"opmatch={op_match} tgt_in_claim={tgt_in_claim}",
    )


def _structure_op_success(s_in, s_out, removed, added, op) -> float:
    if _mol(s_in) is None or _mol(s_out) is None:
        return 0.0
    if op == _ADD and added:
        oi, mo = _count(s_in, added), _count(s_out, added)
        return 1.0 if (oi is not None and mo == oi + 1) else 0.0
    if op == _DEL and removed:
        oi, mo = _count(s_in, removed), _count(s_out, removed)
        return 1.0 if (oi is not None and mo == oi - 1) else 0.0
    if op == _SUB and removed and added:
        oi_r, mo_r = _count(s_in, removed), _count(s_out, removed)
        oi_a, mo_a = _count(s_in, added), _count(s_out, added)
        ok = (
            oi_r is not None
            and mo_r == oi_r - 1
            and oi_a is not None
            and mo_a == oi_a + 1
        )
        return 1.0 if ok else 0.0
    return 0.0


def _preservation_success(s_in, s_out, pe, tr) -> float:
    if _mol(s_in) is None or _mol(s_out) is None:
        return 0.0
    sim = _sim(s_in, s_out)
    hi, ho = _heavy(s_in), _heavy(s_out)
    retention = (ho / hi) if hi else 0.0
    if not (
        sim >= MIN_SCAFFOLD_SIM
        and ho >= MIN_OUTPUT_HEAVY
        and retention >= MIN_HEAVY_RETENTION
    ):
        return 0.0
    actual_dh = ho - hi
    exp = tr["expected_dheavy"]
    if exp is not None:
        if abs(actual_dh - exp) > HEAVY_DELTA_TOL:
            return 0.0
    else:
        if pe["op"] == _ADD and actual_dh <= 0:
            return 0.0
        if pe["op"] == _DEL and actual_dh >= 0:
            return 0.0
    for g in re.findall(r"[a-z][a-z_ ]*[a-z]", tr["preserve_txt"]):
        gg = g.strip().replace(" ", "_")
        ci, co = _count(s_in, gg), _count(s_out, gg)
        if ci is not None and co is not None and ci != co:
            return 0.0
    return 1.0
