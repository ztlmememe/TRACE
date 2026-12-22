from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
CHOICE_SLOT_RE = re.compile(r"^\s*([A-Z*])\s*:\s*([ACGU]{3})\s*$", re.I)
SPARSE_EDIT_SLOT_RE = re.compile(
    r"^\s*(\d+)\s*:\s*([ACGU]{3})\s*>\s*([ACGU]{3})\s*$", re.I
)
CODON_EDIT_RE = re.compile(
    r"(?:pos(?:ition)?|codon(?:\s+index)?|index)?\s*"
    r"([0-9]+)\s*[:.)-]?\s*"
    r"([ACGU]{3})\s*(?:->|=>|to)\s*([ACGU]{3})"
    r"(?:[^\n]*?\baa\s*=?\s*([A-Z*]))?"
    r"(?:[^\n]*?\b(?:dlogCAI|delta_log_cai|delta)\s*=?\s*([+-]?[0-9.]+))?",
    re.I,
)

TARGET_CAI = 0.80
DEFAULT_SIMILARITY_WEIGHT = 0.3
STOP_CODONS = {"UAA", "UAG", "UGA"}

GENETIC_CODE: dict[str, str] = {
    "UUU": "F",
    "UUC": "F",
    "UUA": "L",
    "UUG": "L",
    "UCU": "S",
    "UCC": "S",
    "UCA": "S",
    "UCG": "S",
    "UAU": "Y",
    "UAC": "Y",
    "UAA": "*",
    "UAG": "*",
    "UGU": "C",
    "UGC": "C",
    "UGA": "*",
    "UGG": "W",
    "CUU": "L",
    "CUC": "L",
    "CUA": "L",
    "CUG": "L",
    "CCU": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "CAU": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "CGU": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "AUU": "I",
    "AUC": "I",
    "AUA": "I",
    "AUG": "M",
    "ACU": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "AAU": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "AGU": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GUU": "V",
    "GUC": "V",
    "GUA": "V",
    "GUG": "V",
    "GCU": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "GAU": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "GGU": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

HUMAN_CODON_FRACTION: dict[str, float] = {
    "UAA": 0.28,
    "UAG": 0.20,
    "UGA": 0.52,
    "GCU": 0.26,
    "GCC": 0.40,
    "GCA": 0.23,
    "GCG": 0.11,
    "UGU": 0.45,
    "UGC": 0.55,
    "GAU": 0.46,
    "GAC": 0.54,
    "GAA": 0.42,
    "GAG": 0.58,
    "UUU": 0.45,
    "UUC": 0.55,
    "GGU": 0.16,
    "GGC": 0.34,
    "GGA": 0.25,
    "GGG": 0.25,
    "CAU": 0.41,
    "CAC": 0.59,
    "AUU": 0.36,
    "AUC": 0.48,
    "AUA": 0.16,
    "AAA": 0.42,
    "AAG": 0.58,
    "UUA": 0.07,
    "UUG": 0.13,
    "CUU": 0.13,
    "CUC": 0.20,
    "CUA": 0.07,
    "CUG": 0.41,
    "AUG": 1.00,
    "AAU": 0.46,
    "AAC": 0.54,
    "CCU": 0.28,
    "CCC": 0.33,
    "CCA": 0.27,
    "CCG": 0.11,
    "CAA": 0.25,
    "CAG": 0.75,
    "CGU": 0.08,
    "CGC": 0.19,
    "CGA": 0.11,
    "CGG": 0.21,
    "AGA": 0.20,
    "AGG": 0.20,
    "UCU": 0.18,
    "UCC": 0.22,
    "UCA": 0.15,
    "UCG": 0.06,
    "AGU": 0.15,
    "AGC": 0.24,
    "ACU": 0.24,
    "ACC": 0.36,
    "ACA": 0.28,
    "ACG": 0.12,
    "GUU": 0.18,
    "GUC": 0.24,
    "GUA": 0.11,
    "GUG": 0.47,
    "UGG": 1.00,
    "UAU": 0.43,
    "UAC": 0.57,
}


def _synonymous_codons() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for codon, aa in GENETIC_CODE.items():
        if aa != "*":
            out.setdefault(aa, []).append(codon)
    return out


SYNONYMOUS_CODONS = _synonymous_codons()
_MAX_FRACTION_BY_AA = {
    aa: max(HUMAN_CODON_FRACTION[c] for c in codons)
    for aa, codons in SYNONYMOUS_CODONS.items()
}
RELATIVE_ADAPTIVENESS = {
    codon: (
        1.0
        if GENETIC_CODE[codon] == "*"
        else HUMAN_CODON_FRACTION[codon] / _MAX_FRACTION_BY_AA[GENETIC_CODE[codon]]
    )
    for codon in GENETIC_CODE
}
BEST_CODON_BY_AA = {
    aa: max(
        codons, key=lambda c: (RELATIVE_ADAPTIVENESS[c], HUMAN_CODON_FRACTION[c], c)
    )
    for aa, codons in SYNONYMOUS_CODONS.items()
}


@dataclass(frozen=True)
class CodonEdit:
    pos: int
    before: str
    after: str
    aa: str
    w_before: float
    w_after: float
    dlog_cai: float
    gc_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": self.pos,
            "before": self.before,
            "after": self.after,
            "aa": self.aa,
            "w_before": self.w_before,
            "w_after": self.w_after,
            "dlog_cai": self.dlog_cai,
            "gc_delta": self.gc_delta,
        }


def completion_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if isinstance(value, list) and value:
        return completion_text(value[-1])
    return "" if value is None else str(value)


def prompt_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content", ""))
    if isinstance(value, list):
        return "\n".join(prompt_text(item) for item in value)
    return "" if value is None else str(value)


def clean_cds(value: Any, *, allow_dna: bool = False) -> str:
    if value is None:
        return ""
    seq = str(value).strip().upper().replace(" ", "").replace("\n", "")
    return seq.replace("T", "U") if allow_dna else seq


def split_codons(seq: str) -> list[str]:
    return [seq[i : i + 3] for i in range(0, len(seq), 3)]


def validate_cds(seq: Any, *, allow_dna: bool = False) -> dict[str, Any]:
    cds = clean_cds(seq, allow_dna=allow_dna)
    result = {
        "valid": False,
        "sequence": cds,
        "reason": "",
        "length_match": False,
        "alphabet": False,
        "multiple_of_three": False,
        "has_start": False,
        "has_terminal_stop": False,
        "no_internal_stop": False,
    }
    if not cds:
        result["reason"] = "empty"
        return result
    if not re.fullmatch(r"[ACGU]+", cds):
        result["reason"] = "alphabet"
        return result
    result["alphabet"] = True
    if len(cds) % 3 != 0:
        result["reason"] = "length_not_multiple_of_three"
        return result
    result["multiple_of_three"] = True
    codons = split_codons(cds)
    if not codons or codons[0] != "AUG":
        result["reason"] = "missing_start_aug"
        return result
    result["has_start"] = True
    if codons[-1] not in STOP_CODONS:
        result["reason"] = "missing_terminal_stop"
        return result
    result["has_terminal_stop"] = True
    if any(c in STOP_CODONS for c in codons[:-1]):
        result["reason"] = "internal_stop"
        return result
    result["no_internal_stop"] = True
    result["valid"] = True
    result["reason"] = "ok"
    return result


def translate_cds(seq: str, *, include_stop: bool = False) -> str:
    checked = validate_cds(seq)
    if not checked["valid"]:
        raise ValueError(f"invalid CDS: {checked['reason']}")
    codons = split_codons(checked["sequence"])
    aas = [GENETIC_CODE[c] for c in codons]
    if not include_stop and aas and aas[-1] == "*":
        aas = aas[:-1]
    return "".join(aas)


def protein_hash(protein: str) -> str:
    return hashlib.sha256(protein.encode("utf-8")).hexdigest()


def cai(seq: str) -> float:
    checked = validate_cds(seq)
    if not checked["valid"]:
        raise ValueError(f"invalid CDS: {checked['reason']}")
    logs = []
    for codon in split_codons(checked["sequence"])[:-1]:
        logs.append(math.log(max(RELATIVE_ADAPTIVENESS[codon], 1e-12)))
    return math.exp(sum(logs) / max(1, len(logs)))


def gc_content(seq: str) -> float:
    cds = clean_cds(seq)
    if not cds:
        return 0.0
    return sum(1 for c in cds if c in {"G", "C"}) / len(cds)


def gc_count(seq: str) -> int:
    cds = clean_cds(seq)
    return sum(1 for c in cds if c in {"G", "C"})


def codon_gc(codon: str) -> int:
    return sum(1 for c in codon if c in {"G", "C"})


def synonymous(before: str, after: str) -> bool:
    before = clean_cds(before)
    after = clean_cds(after)
    return (
        len(before) == 3
        and len(after) == 3
        and before in GENETIC_CODE
        and after in GENETIC_CODE
        and GENETIC_CODE[before] != "*"
        and GENETIC_CODE[before] == GENETIC_CODE[after]
    )


def codon_similarity(seq_a: str, seq_b: str) -> float:
    a = clean_cds(seq_a)
    b = clean_cds(seq_b)
    if len(a) != len(b) or len(a) % 3 != 0 or not a:
        return 0.0
    ac = split_codons(a)
    bc = split_codons(b)
    return sum(1 for x, y in zip(ac, bc) if x == y) / len(ac)


def diff_codons(seq_in: str, seq_out: str) -> list[CodonEdit]:
    src = clean_cds(seq_in)
    out = clean_cds(seq_out)
    if len(src) != len(out) or len(src) % 3 != 0:
        return []
    edits: list[CodonEdit] = []
    codons_in = split_codons(src)
    codons_out = split_codons(out)
    length_for_cai = max(1, len(codons_in) - 1)
    for idx, (before, after) in enumerate(zip(codons_in, codons_out), start=1):
        if before == after:
            continue
        aa = GENETIC_CODE.get(before, "?")
        edits.append(
            CodonEdit(
                pos=idx,
                before=before,
                after=after,
                aa=aa,
                w_before=RELATIVE_ADAPTIVENESS.get(before, 0.0),
                w_after=RELATIVE_ADAPTIVENESS.get(after, 0.0),
                dlog_cai=(
                    math.log(max(RELATIVE_ADAPTIVENESS.get(after, 0.0), 1e-12))
                    - math.log(max(RELATIVE_ADAPTIVENESS.get(before, 0.0), 1e-12))
                )
                / length_for_cai,
                gc_delta=codon_gc(after) - codon_gc(before),
            )
        )
    return edits


def apply_codon_edits(seq_in: str, edits: list[dict[str, Any] | CodonEdit]) -> str:
    src = clean_cds(seq_in)
    codons = split_codons(src)
    for edit in edits:
        pos = int(edit.pos if isinstance(edit, CodonEdit) else edit.get("pos", 0))
        before = (
            edit.before
            if isinstance(edit, CodonEdit)
            else clean_cds(edit.get("before", ""))
        )
        after = (
            edit.after
            if isinstance(edit, CodonEdit)
            else clean_cds(edit.get("after", ""))
        )
        if not (1 <= pos <= len(codons)):
            raise ValueError(f"edit position out of range: {pos}")
        if codons[pos - 1] != before:
            raise ValueError(
                f"edit before mismatch at {pos}: expected {codons[pos - 1]}, got {before}"
            )
        codons[pos - 1] = after
    return "".join(codons)


def greedy_cai_teacher(
    seq: str,
    *,
    target_cai: float = TARGET_CAI,
    max_edits: int = 16,
) -> dict[str, Any]:
    checked = validate_cds(seq)
    if not checked["valid"]:
        return {
            "success": False,
            "reason": checked["reason"],
            "target_cds": "",
            "edits": [],
        }
    src = checked["sequence"]
    codons = split_codons(src)
    cai_in = cai(src)
    if cai_in >= target_cai:
        return {
            "success": False,
            "reason": "already_at_target",
            "target_cds": src,
            "edits": [],
        }

    candidates = []
    for zero_idx, codon in enumerate(codons[:-1]):
        aa = GENETIC_CODE[codon]
        best = BEST_CODON_BY_AA[aa]
        if best == codon:
            continue
        delta_log = math.log(RELATIVE_ADAPTIVENESS[best]) - math.log(
            RELATIVE_ADAPTIVENESS[codon]
        )
        candidates.append((delta_log, zero_idx, codon, best))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    out = list(codons)
    for _delta, zero_idx, _before, after in candidates[:max_edits]:
        out[zero_idx] = after
        target = "".join(out)
        if cai(target) >= target_cai:
            edits = diff_codons(src, target)
            return {
                "success": bool(edits),
                "reason": "ok" if edits else "no_op",
                "target_cds": target,
                "edits": edits,
                "cai_in": cai_in,
                "cai_target": cai(target),
                "gc_in": gc_content(src),
                "gc_target": gc_content(target),
            }
    target = "".join(out)
    edits = diff_codons(src, target)
    return {
        "success": False,
        "reason": "target_unreachable_with_edit_cap",
        "target_cds": target,
        "edits": edits,
        "cai_in": cai_in,
        "cai_target": cai(target) if edits else cai_in,
        "gc_in": gc_content(src),
        "gc_target": gc_content(target),
    }


def best_cai_cds(seq: str) -> str:
    checked = validate_cds(seq)
    if not checked["valid"]:
        raise ValueError(f"invalid CDS: {checked['reason']}")
    codons = split_codons(checked["sequence"])
    out = []
    for idx, codon in enumerate(codons, start=1):
        aa = GENETIC_CODE[codon]
        if idx == len(codons):
            out.append(codon)
        else:
            out.append(BEST_CODON_BY_AA[aa])
    return "".join(out)


def dp_gc_cai_teacher(
    seq: str,
    *,
    target_cai: float,
    gc_min_count: int,
    gc_max_count: int,
    max_edits: int = 16,
) -> dict[str, Any]:
    checked = validate_cds(seq)
    if not checked["valid"]:
        return {
            "success": False,
            "reason": checked["reason"],
            "target_cds": "",
            "edits": [],
        }
    src = checked["sequence"]
    codons = split_codons(src)
    if gc_min_count > gc_max_count:
        return {
            "success": False,
            "reason": "invalid_gc_band",
            "target_cds": "",
            "edits": [],
        }

    cai_in = cai(src)
    best_unconstrained = best_cai_cds(src)
    best_gc_count = gc_count(best_unconstrained)
    stop_gc = codon_gc(codons[-1])

    states: dict[tuple[int, int], tuple[float, list[str]]] = {(stop_gc, 0): (0.0, [])}
    for idx, before in enumerate(codons[:-1], start=1):
        aa = GENETIC_CODE[before]
        choices = SYNONYMOUS_CODONS[aa]
        if idx == 1:
            choices = [before]
        new_states: dict[tuple[int, int], tuple[float, list[str]]] = {}
        for (cur_gc, cur_edits), (cur_score, prefix) in states.items():
            for after in choices:
                next_gc = cur_gc + codon_gc(after)
                next_edits = cur_edits + (0 if after == before else 1)
                if next_edits > max_edits:
                    continue
                next_score = cur_score + math.log(
                    max(RELATIVE_ADAPTIVENESS[after], 1e-12)
                )
                next_prefix = prefix + [after]
                key = (next_gc, next_edits)
                prev = new_states.get(key)
                if prev is None or next_score > prev[0] + 1e-12:
                    new_states[key] = (next_score, next_prefix)
        states = new_states

    feasible = [
        (count, score, edit_count, prefix)
        for (count, edit_count), (score, prefix) in states.items()
        if gc_min_count <= count <= gc_max_count
    ]
    if not feasible:
        return {
            "success": False,
            "reason": "gc_band_infeasible",
            "target_cds": "",
            "edits": [],
            "cai_in": cai_in,
            "gc_in": gc_content(src),
            "gc_min_count": gc_min_count,
            "gc_max_count": gc_max_count,
            "best_unconstrained_gc_count": best_gc_count,
            "best_unconstrained_in_band": gc_min_count <= best_gc_count <= gc_max_count,
        }

    chosen_count, _score, _edit_count, chosen_prefix = max(
        feasible,
        key=lambda item: (item[1], -item[2], -abs(item[0] - gc_count(src))),
    )
    target = "".join(chosen_prefix + [codons[-1]])
    edits = diff_codons(src, target)
    cai_target = cai(target)
    if not edits:
        reason = "no_op"
        success = False
    elif len(edits) > max_edits:
        reason = "gc_band_edit_cap"
        success = False
    elif cai_target < target_cai:
        reason = "gc_band_target_unreachable"
        success = False
    else:
        reason = "ok"
        success = True
    return {
        "success": success,
        "reason": reason,
        "target_cds": target,
        "edits": edits,
        "cai_in": cai_in,
        "cai_target": cai_target,
        "gc_in": gc_content(src),
        "gc_target": gc_content(target),
        "gc_count_in": gc_count(src),
        "gc_count_target": chosen_count,
        "gc_min_count": gc_min_count,
        "gc_max_count": gc_max_count,
        "best_unconstrained_cds": best_unconstrained,
        "best_unconstrained_gc": gc_content(best_unconstrained),
        "best_unconstrained_gc_count": best_gc_count,
        "best_unconstrained_in_band": gc_min_count <= best_gc_count <= gc_max_count,
    }


def extract_answer_cds(text: str | None) -> str:
    if not text:
        return ""
    match = ANSWER_RE.search(text)
    if not match:
        return ""
    return clean_cds(match.group(1), allow_dna=False)


def extract_answer_payload(text: str | None) -> str:
    if not text:
        return ""
    match = ANSWER_RE.search(text)
    return match.group(1).strip() if match else ""


def render_choices(target_cds: str) -> str:
    checked = validate_cds(target_cds)
    if not checked["valid"]:
        raise ValueError(f"invalid target CDS: {checked['reason']}")
    slots = []
    for codon in split_codons(checked["sequence"]):
        aa = GENETIC_CODE[codon]
        slots.append(f"{aa}:{codon}")
    return " | ".join(slots)


def render_choices_completion(target_cds: str) -> str:
    return f"<answer>{render_choices(target_cds)}</answer>"


def execute_choices(answer_payload: str, input_cds: str) -> dict[str, Any]:
    checked = validate_cds(input_cds)
    if not checked["valid"]:
        return {
            "valid": False,
            "reason": f"invalid_input:{checked['reason']}",
            "cds": "",
            "slots": [],
        }
    payload = str(answer_payload or "").strip()
    if not payload:
        return {"valid": False, "reason": "empty", "cds": "", "slots": []}
    src_codons = split_codons(checked["sequence"])
    pieces = [part.strip() for part in re.split(r"\s*\|\s*", payload) if part.strip()]
    if len(pieces) != len(src_codons):
        return {
            "valid": False,
            "reason": f"slot_count_mismatch:{len(pieces)}!={len(src_codons)}",
            "cds": "",
            "slots": pieces,
        }

    out_codons = []
    parsed_slots = []
    for idx, (piece, src_codon) in enumerate(zip(pieces, src_codons), start=1):
        match = CHOICE_SLOT_RE.match(piece)
        if not match:
            return {
                "valid": False,
                "reason": f"bad_slot_format:{idx}",
                "cds": "",
                "slots": parsed_slots,
            }
        aa = match.group(1).upper()
        codon = match.group(2).upper()
        expected_aa = GENETIC_CODE[src_codon]
        if aa != expected_aa:
            return {
                "valid": False,
                "reason": f"aa_mismatch:{idx}:{aa}!={expected_aa}",
                "cds": "",
                "slots": parsed_slots,
            }
        if codon not in GENETIC_CODE or GENETIC_CODE[codon] != expected_aa:
            return {
                "valid": False,
                "reason": f"nonsynonymous_choice:{idx}:{aa}:{codon}",
                "cds": "",
                "slots": parsed_slots,
            }
        if idx == 1 and codon != src_codon:
            return {
                "valid": False,
                "reason": f"start_changed:{codon}",
                "cds": "",
                "slots": parsed_slots,
            }
        if idx == len(src_codons) and codon != src_codon:
            return {
                "valid": False,
                "reason": f"stop_changed:{codon}",
                "cds": "",
                "slots": parsed_slots,
            }
        parsed_slots.append({"pos": idx, "aa": aa, "codon": codon})
        out_codons.append(codon)

    cds = "".join(out_codons)
    out_check = validate_cds(cds)
    if not out_check["valid"]:
        return {
            "valid": False,
            "reason": f"executed_invalid:{out_check['reason']}",
            "cds": "",
            "slots": parsed_slots,
        }
    return {"valid": True, "reason": "ok", "cds": cds, "slots": parsed_slots}


def execute_answer_choices(text: str | None, input_cds: str) -> dict[str, Any]:
    payload = extract_answer_payload(text)
    if not payload:
        return {"valid": False, "reason": "missing_answer", "cds": "", "slots": []}
    return execute_choices(payload, input_cds)


def _edit_field(edit: dict[str, Any] | CodonEdit | Any, name: str) -> Any:
    if isinstance(edit, CodonEdit):
        return getattr(edit, name)
    if isinstance(edit, dict):
        return edit.get(name)
    return getattr(edit, name)


def execute_sparse_edits(answer_payload: str, input_cds: str) -> dict[str, Any]:
    checked = validate_cds(input_cds)
    if not checked["valid"]:
        return {
            "valid": False,
            "reason": f"invalid_input:{checked['reason']}",
            "cds": "",
            "slots": [],
        }
    payload = str(answer_payload or "").strip()
    if not payload:
        return {"valid": False, "reason": "empty", "cds": "", "slots": []}

    src_codons = split_codons(checked["sequence"])
    out_codons = list(src_codons)
    pieces = [part.strip() for part in re.split(r"\s*\|\s*", payload) if part.strip()]
    seen: set[int] = set()
    parsed_slots = []
    for idx, piece in enumerate(pieces, start=1):
        match = SPARSE_EDIT_SLOT_RE.match(piece)
        if not match:
            return {
                "valid": False,
                "reason": f"bad_slot_format:{idx}",
                "cds": "",
                "slots": parsed_slots,
            }
        pos = int(match.group(1))
        before = match.group(2).upper()
        after = match.group(3).upper()
        if not (1 <= pos <= len(src_codons)):
            return {
                "valid": False,
                "reason": f"pos_out_of_range:{pos}",
                "cds": "",
                "slots": parsed_slots,
            }
        if pos == 1:
            return {
                "valid": False,
                "reason": "start_edit_forbidden",
                "cds": "",
                "slots": parsed_slots,
            }
        if pos == len(src_codons):
            return {
                "valid": False,
                "reason": "stop_edit_forbidden",
                "cds": "",
                "slots": parsed_slots,
            }
        if src_codons[pos - 1] != before:
            return {
                "valid": False,
                "reason": f"before_mismatch:{pos}:{src_codons[pos - 1]}!={before}",
                "cds": "",
                "slots": parsed_slots,
            }
        if pos in seen:
            return {
                "valid": False,
                "reason": f"duplicate_pos:{pos}",
                "cds": "",
                "slots": parsed_slots,
            }
        if before == after:
            return {
                "valid": False,
                "reason": f"unchanged_edit:{pos}",
                "cds": "",
                "slots": parsed_slots,
            }
        if GENETIC_CODE[before] == "*" or GENETIC_CODE[after] != GENETIC_CODE[before]:
            return {
                "valid": False,
                "reason": f"nonsynonymous:{pos}:{before}>{after}",
                "cds": "",
                "slots": parsed_slots,
            }
        seen.add(pos)
        out_codons[pos - 1] = after
        parsed_slots.append(
            {"pos": pos, "before": before, "after": after, "aa": GENETIC_CODE[before]}
        )

    cds = "".join(out_codons)
    out_check = validate_cds(cds)
    if not out_check["valid"]:
        return {
            "valid": False,
            "reason": f"executed_invalid:{out_check['reason']}",
            "cds": "",
            "slots": parsed_slots,
        }
    return {"valid": True, "reason": "ok", "cds": cds, "slots": parsed_slots}


def execute_answer_sparse(text: str | None, input_cds: str) -> dict[str, Any]:
    payload = extract_answer_payload(text)
    if not payload:
        return {"valid": False, "reason": "missing_answer", "cds": "", "slots": []}
    return execute_sparse_edits(payload, input_cds)


def render_answer_sparse(
    input_cds: str, edits: list[dict[str, Any] | CodonEdit | Any]
) -> str:
    pieces = []
    for edit in edits:
        pos = int(_edit_field(edit, "pos"))
        before = clean_cds(_edit_field(edit, "before"))
        after = clean_cds(_edit_field(edit, "after"))
        pieces.append(f"{pos}:{before}>{after}")
    payload = " | ".join(pieces)
    executed = execute_sparse_edits(payload, input_cds)
    if not executed["valid"]:
        raise ValueError(f"invalid sparse edits: {executed['reason']}")
    return payload


def render_answer_sparse_completion(
    input_cds: str, edits: list[dict[str, Any] | CodonEdit | Any]
) -> str:
    return f"<answer>{render_answer_sparse(input_cds, edits)}</answer>"


def parse_codon_edits(text: str | None) -> list[dict[str, Any]]:
    if not text:
        return []
    edits = []
    for match in CODON_EDIT_RE.finditer(text):
        pos = int(match.group(1))
        before = match.group(2).upper()
        after = match.group(3).upper()
        aa = (match.group(4) or "").upper()
        dlog = match.group(5)
        rec: dict[str, Any] = {"pos": pos, "before": before, "after": after}
        if aa:
            rec["aa"] = aa
        if dlog:
            try:
                rec["dlog_cai"] = float(dlog)
            except ValueError:
                pass
        edits.append(rec)
    return edits


def render_indexed_codons(input_cds: str) -> str:
    codons = split_codons(clean_cds(input_cds))
    return " | ".join(f"{i}:{codon}" for i, codon in enumerate(codons, start=1))


def render_prompt(
    input_cds: str,
    *,
    target_cai: float = TARGET_CAI,
    gc_min_count: int | None = None,
    gc_max_count: int | None = None,
) -> str:
    cds = clean_cds(input_cds)
    gc_clause = ""
    if gc_min_count is not None and gc_max_count is not None:
        nt_len = max(1, len(cds))
        gc_clause = (
            f" Also keep full-CDS GC count between {int(gc_min_count)} and {int(gc_max_count)} "
            f"({int(gc_min_count) / nt_len:.4f}-{int(gc_max_count) / nt_len:.4f} GC fraction)."
        )
    return (
        "Optimize the mRNA coding sequence below for human codon adaptation. "
        f"Return only the changed codon positions as `pos:before>after`, separated by ` | `, "
        f"so the executed CDS has CAI >= {target_cai:.4f}.{gc_clause} "
        "Keep AUG start and terminal stop fixed; all unlisted codons stay as input.\n\n"
        f"Input CDS (mRNA): {cds}\n"
        f"Indexed codons: {render_indexed_codons(cds)}"
    )


def render_answer_completion(target_cds: str) -> str:
    return render_choices_completion(target_cds)


def render_trace_completion(
    input_cds: str,
    target_cds: str,
    edits: list[CodonEdit],
    *,
    target_cai: float = TARGET_CAI,
    gc_min_count: int | None = None,
    gc_max_count: int | None = None,
) -> str:
    protein = translate_cds(input_cds)
    cai_in = cai(input_cds)
    cai_out = cai(target_cds)
    gc_in = gc_content(input_cds)
    gc_out = gc_content(target_cds)
    edit_lines = []
    for edit in edits:
        edit_lines.append(
            f"  - index {edit.pos}: {edit.before} -> {edit.after}; "
            f"aa={edit.aa}; synonymous=yes; dlogCAI={edit.dlog_cai:+.6f}"
        )
    gc_objective = ""
    gc_check = ""
    if gc_min_count is not None and gc_max_count is not None:
        out_count = gc_count(target_cds)
        gc_objective = (
            f" and keep GC count in [{int(gc_min_count)}, {int(gc_max_count)}]"
        )
        gc_check = f"; GC_count={out_count}; GC_in_band=yes"
    return (
        "<think>\n"
        f"OBJECTIVE: Raise human CAI to >= {target_cai:.4f}{gc_objective} while preserving the encoded protein.\n"
        "STRATEGY: Replace low-weight codons with higher-weight synonymous codons; keep length, start codon, terminal stop, and every amino acid fixed.\n"
        "CODON EDITS:\n" + "\n".join(edit_lines) + "\n"
        f"PROPERTY INTENT: CAI {cai_in:.4f} -> {cai_out:.4f}; GC {gc_in:.4f} -> {gc_out:.4f}.\n"
        f"PRESERVE: protein_hash={protein_hash(protein)[:16]}; protein_length={len(protein)}; translate(output)==translate(input).\n"
        "CHECKS: replay_edits=target_cds; answer_sparse_execute=target_cds; all_edits_synonymous=yes; alphabet=ACGU; len%3=0; start=AUG; "
        f"terminal_stop_unchanged=yes; no_internal_stop=yes; protein_equal=yes; non_noop=yes; CAI>=target=yes{gc_check}.\n"
        "</think>"
        f"<answer>{render_answer_sparse(input_cds, edits)}</answer>"
    )


def _item(value: Any, idx: int) -> Any:
    if isinstance(value, list):
        return value[idx] if idx < len(value) else None
    return value


def input_cds_for_idx(
    idx: int, prompts: Any = None, kwargs: dict[str, Any] | None = None
) -> str:
    kwargs = kwargs or {}
    for key in ("input_cds", "source_cds", "original_cds"):
        value = _item(kwargs.get(key), idx)
        if value:
            return clean_cds(value)
    ptext = prompt_text(_item(prompts, idx) if isinstance(prompts, list) else prompts)
    match = re.search(r"Input CDS \(mRNA\):\s*([ACGU]+)", ptext, re.I)
    return clean_cds(match.group(1)) if match else ""


def target_cds_for_idx(idx: int, kwargs: dict[str, Any] | None = None) -> str:
    kwargs = kwargs or {}
    for key in ("target_cds", "solution", "gold_target_cds"):
        value = _item(kwargs.get(key), idx)
        if value:
            return clean_cds(value)
    return ""


def target_cai_for_idx(
    idx: int,
    kwargs: dict[str, Any] | None = None,
    default: float = TARGET_CAI,
) -> float:
    kwargs = kwargs or {}
    for key in ("target_cai", "cai_target", "gold_target_cai"):
        value = _item(kwargs.get(key), idx)
        if value is not None and value != "":
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return float(default)


def target_gc_band_for_idx(
    idx: int,
    kwargs: dict[str, Any] | None = None,
) -> tuple[int | None, int | None]:
    kwargs = kwargs or {}
    lows = ("gc_min_count", "target_gc_min_count", "gc_count_min")
    highs = ("gc_max_count", "target_gc_max_count", "gc_count_max")

    def _read(keys: tuple[str, ...]) -> int | None:
        for key in keys:
            value = _item(kwargs.get(key), idx)
            if value is not None and value != "":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        return None

    return _read(lows), _read(highs)


def score_codon_answer(
    input_cds: str,
    output_cds: str,
    *,
    target_cai: float = TARGET_CAI,
    similarity_weight: float = DEFAULT_SIMILARITY_WEIGHT,
    gc_min_count: int | None = None,
    gc_max_count: int | None = None,
) -> dict[str, Any]:
    src = clean_cds(input_cds)
    out = clean_cds(output_cds)
    base = {
        "reward": 0.0,
        "success": 0.0,
        "valid_cds": 0.0,
        "protein_equal": 0.0,
        "non_noop": 0.0,
        "length_match": 0.0,
        "terminal_stop_unchanged": 0.0,
        "cai": 0.0,
        "cai_in": 0.0,
        "gc": 0.0,
        "gc_in": 0.0,
        "gc_count": 0.0,
        "gc_count_in": 0.0,
        "gc_min_count": float(gc_min_count) if gc_min_count is not None else 0.0,
        "gc_max_count": float(gc_max_count) if gc_max_count is not None else 0.0,
        "gc_in_band": 1.0 if gc_min_count is None or gc_max_count is None else 0.0,
        "codon_similarity": 0.0,
        "edit_count": 0,
        "reason": "",
    }
    src_check = validate_cds(src)
    if not src_check["valid"]:
        base["reason"] = f"invalid_input:{src_check['reason']}"
        return base
    try:
        base["cai_in"] = cai(src)
        base["gc_in"] = gc_content(src)
        base["gc_count_in"] = float(gc_count(src))
    except ValueError:
        pass
    out_check = validate_cds(out)
    if not out_check["valid"]:
        base["reason"] = f"invalid_output:{out_check['reason']}"
        return base
    base["valid_cds"] = 1.0
    if len(src) != len(out):
        base["reason"] = "length_mismatch"
        return base
    base["length_match"] = 1.0
    if split_codons(src)[-1] != split_codons(out)[-1]:
        base["reason"] = "terminal_stop_changed"
        return base
    base["terminal_stop_unchanged"] = 1.0
    if src == out:
        base["reason"] = "no_op"
        return base
    base["non_noop"] = 1.0
    if translate_cds(src) != translate_cds(out):
        base["reason"] = "protein_changed"
        return base
    base["protein_equal"] = 1.0
    out_cai = cai(out)
    sim = codon_similarity(src, out)
    edits = diff_codons(src, out)
    base.update(
        {
            "cai": out_cai,
            "gc": gc_content(out),
            "gc_count": float(gc_count(out)),
            "codon_similarity": sim,
            "edit_count": len(edits),
        }
    )
    if out_cai < target_cai:
        base["reason"] = "cai_below_target"
        return base
    if gc_min_count is not None and gc_max_count is not None:
        out_gc_count = int(base["gc_count"])
        if not (int(gc_min_count) <= out_gc_count <= int(gc_max_count)):
            base["reason"] = "gc_out_of_band"
            return base
        base["gc_in_band"] = 1.0
    base["success"] = 1.0
    base["reason"] = "ok"
    base["reward"] = 1.0 + similarity_weight * sim
    return base


def process_scores(
    completion: str,
    input_cds: str,
    output_cds: str,
    *,
    target_cds: str = "",
    target_cai: float = TARGET_CAI,
    gc_min_count: int | None = None,
    gc_max_count: int | None = None,
) -> dict[str, float]:
    text = completion or ""
    required_sections = [
        "OBJECTIVE",
        "STRATEGY",
        "CODON EDITS",
        "PROPERTY INTENT",
        "PRESERVE",
        "CHECKS",
    ]
    present = sum(
        1
        for section in required_sections
        if re.search(rf"\b{re.escape(section)}\b", text, re.I)
    )
    parsed = parse_codon_edits(text)
    parseable = 1.0 if parsed else 0.0
    c_score = 0.5 * (present / len(required_sections)) + 0.5 * parseable

    src = clean_cds(input_cds)
    out = clean_cds(output_cds)
    target = clean_cds(target_cds)
    expected = (
        {(edit.pos, edit.before, edit.after) for edit in diff_codons(src, target)}
        if target
        else set()
    )
    src_codons = split_codons(src) if len(src) % 3 == 0 else []
    out_codons = split_codons(out) if len(out) % 3 == 0 else []

    k_vals = []
    d_exec_vals = []
    for edit in parsed:
        pos = int(edit["pos"])
        before = edit["before"]
        after = edit["after"]
        before_match = (
            1.0
            if 1 <= pos <= len(src_codons) and src_codons[pos - 1] == before
            else 0.0
        )
        synonym_ok = 1.0 if synonymous(before, after) else 0.0
        aa_claim = str(edit.get("aa") or "").upper()
        aa_ok = 1.0
        if aa_claim:
            aa_ok = (
                1.0
                if GENETIC_CODE.get(before) == aa_claim
                and GENETIC_CODE.get(after) == aa_claim
                else 0.0
            )
        expected_ok = 1.0 if not expected or (pos, before, after) in expected else 0.0
        k_vals.append(
            1.0 if before_match and synonym_ok and aa_ok and expected_ok else 0.0
        )
        d_exec_vals.append(
            1.0 if 1 <= pos <= len(out_codons) and out_codons[pos - 1] == after else 0.0
        )
    k_score = sum(k_vals) / len(k_vals) if k_vals else 0.0
    d_exec = sum(d_exec_vals) / len(d_exec_vals) if d_exec_vals else 0.0

    actual_positions = {edit.pos for edit in diff_codons(src, out)}
    claimed_positions = {int(edit["pos"]) for edit in parsed}
    no_extra = (
        1.0 if actual_positions and actual_positions <= claimed_positions else 0.0
    )
    outcome = score_codon_answer(
        src,
        out,
        target_cai=target_cai,
        similarity_weight=0.0,
        gc_min_count=gc_min_count,
        gc_max_count=gc_max_count,
    )
    checks = [
        outcome["valid_cds"],
        outcome["length_match"],
        outcome["terminal_stop_unchanged"],
        outcome["protein_equal"],
        outcome["non_noop"],
        1.0 if outcome.get("cai", 0.0) >= target_cai else 0.0,
    ]
    if gc_min_count is not None and gc_max_count is not None:
        checks.append(outcome.get("gc_in_band", 0.0))
    d_checks = sum(float(x) for x in checks) / len(checks)
    d_score = 0.5 * d_exec + 0.25 * no_extra + 0.25 * d_checks
    process = 0.2 * c_score + 0.3 * k_score + 0.5 * d_score
    return {
        "C": max(0.0, min(1.0, c_score)),
        "K": max(0.0, min(1.0, k_score)),
        "D": max(0.0, min(1.0, d_score)),
        "process": max(0.0, min(1.0, process)),
        "claimed_edit_count": float(len(parsed)),
        "actual_edit_count": float(len(actual_positions)),
    }


def score_completion(
    completion: str,
    input_cds: str,
    *,
    target_cds: str = "",
    target_cai: float = TARGET_CAI,
    similarity_weight: float = DEFAULT_SIMILARITY_WEIGHT,
    answer_format: str = "sparse_edit_v1",
    gc_min_count: int | None = None,
    gc_max_count: int | None = None,
) -> dict[str, Any]:
    answer_raw = extract_answer_payload(completion)
    normalized_format = (answer_format or "sparse_edit_v1").lower()
    if normalized_format in {"choices_v1", "full_choices_v1", "choices"}:
        executed = execute_answer_choices(completion, input_cds)
        invalid_prefix = "invalid_choices"
    elif normalized_format in {"sparse_edit_v1", "sparse_edits_v1", "sparse"}:
        executed = execute_answer_sparse(completion, input_cds)
        invalid_prefix = "invalid_sparse"
    else:
        raise ValueError(f"unknown Codon answer_format={answer_format!r}")
    answer = executed["cds"] if executed["valid"] else ""
    choice_length_fail = 0.0
    choice_stop_fail = 0.0
    choice_protein_fail = 0.0
    if executed["valid"]:
        src = clean_cds(input_cds)
        out = executed["cds"]
        choice_length_fail = 0.0 if len(src) == len(out) else 1.0
        choice_stop_fail = (
            0.0 if split_codons(src)[-1] == split_codons(out)[-1] else 1.0
        )
        try:
            choice_protein_fail = (
                0.0 if translate_cds(src) == translate_cds(out) else 1.0
            )
        except Exception:
            choice_protein_fail = 1.0
    outcome = score_codon_answer(
        input_cds,
        answer,
        target_cai=target_cai,
        similarity_weight=similarity_weight,
        gc_min_count=gc_min_count,
        gc_max_count=gc_max_count,
    )
    if not executed["valid"]:
        outcome["reason"] = f"{invalid_prefix}:{executed['reason']}"
    proc = process_scores(
        completion,
        input_cds,
        answer,
        target_cds=target_cds,
        target_cai=target_cai,
        gc_min_count=gc_min_count,
        gc_max_count=gc_max_count,
    )
    return {
        **outcome,
        **proc,
        "answer_cds": answer,
        "answer_raw": answer_raw,
        "answer_format": normalized_format,
        "valid_choices": 1.0 if executed["valid"] else 0.0,
        "choices_reason": executed["reason"],
        "choice_length_fail": choice_length_fail,
        "choice_stop_fail": choice_stop_fail,
        "choice_protein_fail": choice_protein_fail,
        "outcome_reward": float(outcome["reward"]),
        "process_bonus": 0.0,
        "reward": float(outcome["reward"]),
    }
