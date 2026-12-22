from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


SYNONYM = {
    "MR": "MR",
    "molar refractivity": "MR",
    "molar refraction": "MR",
    "LogP": "LogP",
    "logP": "LogP",
    "logp": "LogP",
    "lipophilicity": "LogP",
    "log P": "LogP",
    "octanol-water partition": "LogP",
    "QED": "QED",
    "qed": "QED",
    "drug-likeness": "QED",
    "drug likeness": "QED",
    "drug-like": "QED",
    "molecular weight": "MolWt",
    "MW": "MolWt",
    "MolWt": "MolWt",
    "molwt": "MolWt",
    "polarity": "TPSA",
    "polar surface area": "TPSA",
    "TPSA": "TPSA",
    "tpsa": "TPSA",
}

GROUP_SMILES = {
    "OH": "[OH]",
    "hydroxyl": "[OH]",
    "CH3": "[CH3]",
    "methyl": "[CH3]",
    "NH2": "[NH2]",
    "amino": "[NH2]",
    "F": "[F]",
    "Cl": "[Cl]",
    "Br": "[Br]",
    "I": "[I]",
}

GROUP_ATTACH_SMILES = {
    "OH": "O",
    "hydroxyl": "O",
    "CH3": "C",
    "methyl": "C",
    "NH2": "N",
    "amino": "N",
    "F": "F",
    "Cl": "Cl",
    "Br": "Br",
    "I": "I",
}

GROUP_QUERY_SMARTS = {
    "OH": "[OX2H]",
    "hydroxyl": "[OX2H]",
    "CH3": "[CH3]",
    "methyl": "[CH3]",
    "NH2": "[NX3H2]",
    "amino": "[NX3H2]",
    "F": "[F]",
    "Cl": "[Cl]",
    "Br": "[Br]",
    "I": "[I]",
}


@dataclass(frozen=True)
class Operation:
    op_type: str
    op_args: dict[str, str]


OP_PATTERNS: list[tuple[re.Pattern[str], Callable[[re.Match[str]], Operation]]] = [
    (
        re.compile(
            r"(?:replace|replaced|replacing|substitute|substituted|substituting)?\s*"
            r"([A-Z][a-z]?)\s*(?:with|to|→|->)\s*([A-Z][a-z]?)",
            re.IGNORECASE,
        ),
        lambda m: Operation(
            "substitute_atom",
            {"from": _element_case(m.group(1)), "to": _element_case(m.group(2))},
        ),
    ),
    (
        re.compile(
            r"\b(?:add|adds|added|adding)\s+(?:a|an|one)?\s*[-]?([A-Za-z0-9]+)\b",
            re.IGNORECASE,
        ),
        lambda m: Operation("add_group", {"group": _group_key(m.group(1))}),
    ),
    (
        re.compile(
            r"\b(?:remove|removes|removed|removing|delete|deleted|deleting)\s+(?:a|an|one)?\s*[-]?([A-Za-z0-9]+)\b",
            re.IGNORECASE,
        ),
        lambda m: Operation("remove_group", {"group": _group_key(m.group(1))}),
    ),
]


def _element_case(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return value
    return value[0].upper() + value[1:].lower()


def _group_key(value: str) -> str:
    value = (value or "").strip().lstrip("-")
    upper = value.upper()
    if upper in GROUP_SMILES:
        return upper
    lower = value.lower()
    if lower in GROUP_SMILES:
        return lower
    return value


def normalize_property(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text or text.lower() == "none":
        return None
    return SYNONYM.get(text) or SYNONYM.get(text.lower())


def match_op(text: str | None) -> Operation | None:
    if not text:
        return None
    normalized = re.sub(r"\s+", " ", text.strip())
    for pattern, builder in OP_PATTERNS:
        match = pattern.search(normalized)
        if match:
            op = builder(match)
            if (
                op.op_type in {"add_group", "remove_group"}
                and op.op_args.get("group") not in GROUP_SMILES
            ):
                return None
            return op
    return None


def claim_to_operation(claim: dict[str, str]) -> Operation | None:
    return match_op(f"{claim.get('operation', '')} {claim.get('target', '')}")


def edit_to_operation(edit: dict[str, str]) -> Operation | None:
    return match_op(f"{edit.get('operation', '')} {edit.get('target', '')}")
