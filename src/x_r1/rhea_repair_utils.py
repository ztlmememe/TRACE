from __future__ import annotations

import json
import random
import re
from itertools import combinations, product
from typing import Any

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
EDIT_SLOT_RE = re.compile(r"^\s*(\d+)\s*[:=]\s*([+-]?\d+)\s*$")

SIMILARITY_WEIGHT = 0.3
S_RHEA_ANSWER_V1 = (
    "You repair corrupted biochemical reactions. You are given a reaction whose "
    "stoichiometry has been damaged and a table of every participant with its "
    "slot index, molecular formula, and electric charge. Output an edit program "
    "that makes the reaction balanced: every chemical element and the total "
    "charge must be conserved between the two sides, with at least one reactant "
    "and at least one product.\n"
    "Address participants by slot index. Each participant has a signed "
    "coefficient: negative = reactant side, positive = product side, 0 = absent. "
    "Return only the slots you change, as `slot:coeff` separated by ` | ` inside "
    "<answer></answer>; unlisted slots keep their current coefficient. "
    "Example: <answer>0:-1 | 4:2</answer>."
)
S_RHEA_TRACE_V1 = (
    S_RHEA_ANSWER_V1
    + "\nFirst reason inside <think></think> using this exact contract, then give "
    "the <answer>:\n"
    "ELEMENT DELTA: per-element (left_count - right_count) of the corrupted "
    "reaction, computed from the given formulas.\n"
    "CHARGE DELTA: (left_charge - right_charge) of the corrupted reaction.\n"
    "EDIT PLAN: the slot coefficient changes that drive every delta to zero.\n"
    "PRESERVE: the slots you leave unchanged.\n"
    "CHECKS: that every element delta and the charge delta become zero and the "
    "reaction stays non-degenerate."
)

SYSTEMS = {
    "rhea_answer_v1": S_RHEA_ANSWER_V1,
    "rhea_trace_v1": S_RHEA_TRACE_V1,
}


def completion_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if isinstance(value, list) and value:
        return completion_text(value[-1])
    return "" if value is None else str(value)


def _item(value: Any, idx: int) -> Any:
    if isinstance(value, (list, tuple)):
        return value[idx] if idx < len(value) else None
    try:
        import pandas as pd
    except Exception:
        pd = None
    if (
        hasattr(value, "__len__")
        and hasattr(value, "__getitem__")
        and not isinstance(value, (str, bytes, dict))
    ):
        try:
            return value[idx]
        except Exception:
            return value
    return value


def state_from_usable(rec: dict[str, Any]) -> dict[str, Any]:
    species: list[dict[str, Any]] = []
    gold: list[int] = []
    for comp in rec["reactants"]:
        species.append(
            {
                "smi": comp["smi"],
                "formula": dict(comp["formula"]),
                "charge": int(comp["charge"]),
            }
        )
        gold.append(-int(comp["coeff"]))
    for comp in rec["products"]:
        species.append(
            {
                "smi": comp["smi"],
                "formula": dict(comp["formula"]),
                "charge": int(comp["charge"]),
            }
        )
        gold.append(int(comp["coeff"]))
    return {"rhea_id": rec.get("rhea_id"), "species": species, "gold": gold}


def elements_of(species: list[dict[str, Any]]) -> list[str]:
    return sorted({e for comp in species for e in comp["formula"]})


def side_deltas(
    species: list[dict[str, Any]], coeffs: list[int]
) -> tuple[dict[str, int], int]:
    el = {e: 0 for e in elements_of(species)}
    charge = 0
    for comp, c in zip(species, coeffs):
        contrib = -int(c)
        for e, n in comp["formula"].items():
            el[e] += contrib * n
        charge += contrib * int(comp["charge"])
    return el, charge


def is_balanced(species: list[dict[str, Any]], coeffs: list[int]) -> bool:
    el, ch = side_deltas(species, coeffs)
    return all(v == 0 for v in el.values()) and ch == 0


def is_non_degenerate(coeffs: list[int]) -> bool:
    return any(c < 0 for c in coeffs) and any(c > 0 for c in coeffs)


def corrupt(
    gold: list[int], rng: random.Random, n_ops: int, cmax: int
) -> list[int] | None:
    n = len(gold)
    if n < 2:
        return None
    k = min(n_ops, n)
    idxs = rng.sample(range(n), k)
    c = list(gold)
    for i in idxs:
        op = rng.choice(["coeff", "drop", "move"])
        cur = int(c[i])
        if op == "drop":
            c[i] = 0
        elif op == "move":
            c[i] = -cur if cur != 0 else rng.randint(1, cmax)
        else:
            mag = abs(cur) if cur != 0 else 1
            sign = 1 if cur >= 0 else -1
            choices = [m for m in range(1, cmax + 1) if m != mag]
            c[i] = sign * rng.choice(choices)
    if c == list(gold):
        return None
    return c


def cmax_for(gold: list[int]) -> int:
    return min(12, max(6, max(abs(int(x)) for x in gold) + 1))


def min_edit_depth(
    species: list[dict[str, Any]], c_corr: list[int], cmax: int, cap: int = 4
) -> int | None:
    n = len(c_corr)
    if is_balanced(species, c_corr) and is_non_degenerate(c_corr):
        return 0
    elements = elements_of(species)
    rows = [[comp["formula"].get(e, 0) for comp in species] for e in elements]
    rows.append([int(comp["charge"]) for comp in species])
    vals = list(range(-cmax, cmax + 1))

    def matvec(c):
        return [sum(rows[r][i] * c[i] for i in range(n)) for r in range(len(rows))]

    for d in range(1, cap + 1):
        for combo in combinations(range(n), d):
            base = list(c_corr)
            for j in combo:
                base[j] = 0
            b_others = matvec(base)
            cols = [[rows[r][j] for j in combo] for r in range(len(rows))]
            for assign in product(vals, repeat=d):
                if any(assign[k] == c_corr[combo[k]] for k in range(d)):
                    continue
                ok = True
                for r in range(len(rows)):
                    s = b_others[r] + sum(cols[r][k] * assign[k] for k in range(d))
                    if s != 0:
                        ok = False
                        break
                if not ok:
                    continue
                cand = list(base)
                for k, j in enumerate(combo):
                    cand[j] = assign[k]
                if is_non_degenerate(cand):
                    return d
    return None


def extract_answer_payload(text: str | None) -> str:
    if not text:
        return ""
    m = ANSWER_RE.search(text)
    return m.group(1).strip() if m else ""


def parse_edits(payload: str) -> dict[str, Any]:
    payload = str(payload or "").strip()
    if not payload:
        return {"valid": False, "reason": "empty", "edits": {}}
    pieces = [p.strip() for p in re.split(r"[|\n,]+", payload) if p.strip()]
    if not pieces:
        return {"valid": False, "reason": "empty", "edits": {}}
    edits: dict[int, int] = {}
    for i, piece in enumerate(pieces):
        m = EDIT_SLOT_RE.match(piece)
        if not m:
            return {
                "valid": False,
                "reason": f"bad_slot_format:{piece[:24]}",
                "edits": {},
            }
        slot = int(m.group(1))
        coeff = int(m.group(2))
        if slot in edits:
            return {"valid": False, "reason": f"duplicate_slot:{slot}", "edits": {}}
        edits[slot] = coeff
    return {"valid": True, "reason": "ok", "edits": edits}


def execute_edits(edits: dict[int, int], c_corr: list[int]) -> dict[str, Any]:
    n = len(c_corr)
    out = list(c_corr)
    for slot, coeff in edits.items():
        if not (0 <= slot < n):
            return {"valid": False, "reason": f"slot_out_of_range:{slot}", "coeffs": []}
        out[slot] = int(coeff)
    return {"valid": True, "reason": "ok", "coeffs": out}


def execute_answer(text: str | None, c_corr: list[int]) -> dict[str, Any]:
    payload = extract_answer_payload(text)
    if not payload:
        return {"valid": False, "reason": "missing_answer", "coeffs": []}
    parsed = parse_edits(payload)
    if not parsed["valid"]:
        return {"valid": False, "reason": parsed["reason"], "coeffs": []}
    return execute_edits(parsed["edits"], c_corr)


def similarity(c_corr: list[int], c_out: list[int]) -> float:
    n = len(c_corr)
    if n == 0 or len(c_out) != n:
        return 0.0
    unchanged = sum(1 for a, b in zip(c_corr, c_out) if int(a) == int(b))
    return unchanged / n


def score_rhea_answer(
    text_or_coeffs: Any,
    species: list[dict[str, Any]],
    c_corr: list[int],
    *,
    similarity_weight: float = SIMILARITY_WEIGHT,
) -> dict[str, Any]:
    base = {
        "reward": 0.0,
        "success": 0.0,
        "valid_parse": 0.0,
        "balanced": 0.0,
        "non_degenerate": 0.0,
        "similarity": 0.0,
        "n_changed": 0,
        "reason": "",
    }
    if isinstance(text_or_coeffs, list):
        executed = {
            "valid": True,
            "reason": "ok",
            "coeffs": [int(x) for x in text_or_coeffs],
        }
    else:
        executed = execute_answer(text_or_coeffs, c_corr)
    if not executed["valid"]:
        base["reason"] = f"invalid_answer:{executed['reason']}"
        return base
    base["valid_parse"] = 1.0
    out = executed["coeffs"]
    sim = similarity(c_corr, out)
    base["similarity"] = sim
    base["n_changed"] = sum(1 for a, b in zip(c_corr, out) if int(a) != int(b))
    if not is_non_degenerate(out):
        base["reason"] = "degenerate"
        return base
    base["non_degenerate"] = 1.0
    if not is_balanced(species, out):
        base["reason"] = "not_balanced"
        return base
    base["balanced"] = 1.0
    base["success"] = 1.0
    base["reason"] = "ok"
    base["reward"] = 1.0 + similarity_weight * sim
    return base


def teacher_edits(c_corr: list[int], gold: list[int]) -> dict[int, int]:
    return {i: int(gold[i]) for i in range(len(gold)) if int(c_corr[i]) != int(gold[i])}


def render_answer_sparse(edits: dict[int, int]) -> str:
    pieces = [f"{slot}:{coeff}" for slot, coeff in sorted(edits.items())]
    return " | ".join(pieces)


def render_answer_completion(edits: dict[int, int]) -> str:
    return f"<answer>{render_answer_sparse(edits)}</answer>"


def _slot_table(species: list[dict[str, Any]], coeffs: list[int]) -> str:
    lines = []
    for i, (comp, c) in enumerate(zip(species, coeffs)):
        formula = "".join(f"{e}{comp['formula'][e]}" for e in sorted(comp["formula"]))
        lines.append(
            f"  slot {i}: {comp['smi']} | formula={formula} | charge={comp['charge']:+d} | coeff={int(c):+d}"
        )
    return "\n".join(lines)


def _format_reaction(species: list[dict[str, Any]], coeffs: list[int]) -> str:
    left = [f"{-int(c)} [slot {i}]" for i, c in enumerate(coeffs) if int(c) < 0]
    right = [f"{int(c)} [slot {i}]" for i, c in enumerate(coeffs) if int(c) > 0]
    return (" + ".join(left) or "(none)") + " -> " + (" + ".join(right) or "(none)")


def render_prompt(species: list[dict[str, Any]], c_corr: list[int]) -> str:
    return (
        "Repair this corrupted biochemical reaction so it is balanced (every "
        "element and total charge conserved between the two sides), with at least "
        "one reactant and one product.\n\n"
        f"Corrupted reaction (signed coefficients; negative = reactant, positive "
        f"= product, 0 = absent):\n{_format_reaction(species, c_corr)}\n\n"
        f"Participants:\n{_slot_table(species, c_corr)}\n\n"
        "Return only the slots you change as `slot:coeff` separated by ` | ` "
        "inside <answer></answer>; unlisted slots keep their current coefficient."
    )


def render_trace_completion(
    species: list[dict[str, Any]], c_corr: list[int], gold: list[int]
) -> str:
    el_delta, ch_delta = side_deltas(species, c_corr)
    edits = teacher_edits(c_corr, gold)
    el_str = "; ".join(f"{e}:{el_delta[e]:+d}" for e in sorted(el_delta)) or "(none)"
    plan_lines = []
    for slot in sorted(edits):
        plan_lines.append(
            f"  - slot {slot} ({species[slot]['smi']}): coeff {int(c_corr[slot]):+d} -> {int(edits[slot]):+d}"
        )
    preserve = [
        i
        for i in range(len(gold))
        if int(c_corr[i]) == int(gold[i]) and int(gold[i]) != 0
    ]
    preserve_str = ", ".join(f"slot {i}" for i in preserve) or "(none)"
    return (
        "<think>\n"
        f"ELEMENT DELTA (left - right, from formulas): {el_str}\n"
        f"CHARGE DELTA (left - right): {ch_delta:+d}\n"
        "EDIT PLAN (slot coefficient changes that zero every delta):\n"
        + "\n".join(plan_lines)
        + "\n"
        f"PRESERVE (slots left unchanged): {preserve_str}\n"
        "CHECKS: after edits every element delta = 0; charge delta = 0; "
        ">=1 reactant and >=1 product.\n"
        "</think>" + render_answer_completion(edits)
    )


_EL_DELTA_RE = re.compile(r"ELEMENT DELTA[^\n:]*:\s*([^\n]*)", re.I)
_CH_DELTA_RE = re.compile(r"CHARGE DELTA[^\n:]*:\s*([+-]?\d+)", re.I)
_PLAN_SLOT_RE = re.compile(r"slot\s+(\d+)\b[^\n]*?->\s*([+-]?\d+)", re.I)
_REQUIRED_SECTIONS = [
    "ELEMENT DELTA",
    "CHARGE DELTA",
    "EDIT PLAN",
    "PRESERVE",
    "CHECKS",
]


def _parse_claimed_element_delta(text: str) -> dict[str, int] | None:
    m = _EL_DELTA_RE.search(text)
    if not m:
        return None
    body = m.group(1)
    out: dict[str, int] = {}
    for em in re.finditer(r"([A-Z][a-z]?)\s*:\s*([+-]?\d+)", body):
        out[em.group(1)] = int(em.group(2))
    return out


def process_scores(
    completion: str,
    species: list[dict[str, Any]],
    c_corr: list[int],
) -> dict[str, float]:
    text = completion or ""
    present = sum(1 for s in _REQUIRED_SECTIONS if re.search(re.escape(s), text, re.I))
    executed = execute_answer(text, c_corr)
    parse_ok = 1.0 if executed["valid"] else 0.0
    c_score = 0.5 * (present / len(_REQUIRED_SECTIONS)) + 0.5 * parse_ok

    true_el, true_ch = side_deltas(species, c_corr)
    claimed_el = _parse_claimed_element_delta(text)
    ch_m = _CH_DELTA_RE.search(text)
    k_el = (
        1.0
        if claimed_el is not None
        and {k: v for k, v in claimed_el.items() if v != 0}
        == {k: v for k, v in true_el.items() if v != 0}
        and all(claimed_el.get(k, 0) == v for k, v in true_el.items())
        else 0.0
    )
    k_ch = 1.0 if ch_m is not None and int(ch_m.group(1)) == true_ch else 0.0
    k_score = 0.5 * k_el + 0.5 * k_ch

    d_score = 0.0
    if executed["valid"]:
        out = executed["coeffs"]
        if is_non_degenerate(out) and is_balanced(species, out):
            d_score = 1.0
    return {
        "C": max(0.0, min(1.0, c_score)),
        "K": max(0.0, min(1.0, k_score)),
        "D": max(0.0, min(1.0, d_score)),
    }


def state_for_idx(idx: int, kwargs: dict[str, Any] | None) -> dict[str, Any] | None:
    kwargs = kwargs or {}
    raw = None
    for key in ("rhea_state", "state", "rhea_state_json"):
        v = _item(kwargs.get(key), idx)
        if v:
            raw = v
            break
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if not isinstance(raw, dict) or "species" not in raw or "corrupt" not in raw:
        return None
    return raw


def encode_state(species: list[dict[str, Any]], c_corr: list[int]) -> str:
    return json.dumps(
        {"species": species, "corrupt": [int(x) for x in c_corr]}, ensure_ascii=False
    )
