from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

try:
    from rdkit import Chem
except ImportError as e:
    raise ImportError(
        "rdkit-pypi is required for rule_edit_consistency. "
        "Install in the repo-qwen3-train conda env."
    ) from e


GROUP_VOCAB = (
    "hydroxyl",
    "amine",
    "carboxyl",
    "amide",
    "nitro",
    "nitrile",
    "aldehyde",
    "thiol",
    "halo",
    "benzene_ring",
)

GROUP_ALIAS = [
    (r"\bbenzene[\s\-_]?ring\b", "benzene_ring"),
    (r"\bphenyl(?:\s+group|\s+ring)?\b", "benzene_ring"),
    (r"\baromatic\s+ring\b", "benzene_ring"),
    (r"\bcarboxylic\s+acid\b", "carboxyl"),
    (r"\bcarboxyl(?:ic|ate)?(?:\s+group)?\b", "carboxyl"),
    (r"\bnitr(?:o|ogroup)\b", "nitro"),
    (r"\bnitro\s+group\b", "nitro"),
    (r"\bnitrile\b|\bcyano(?:\s+group)?\b|\bcyanide\b|\bC#N\b|\b-CN\b", "nitrile"),
    (r"\bamide(?:\s+group)?\b|\bcarboxamide\b|\bCONH2\b", "amide"),
    (r"\bamin(?:e|o)(?:\s+group)?\b|\bNH2\b|\b-NH2\b", "amine"),
    (r"\bhydroxyl(?:\s+group)?\b|\b-?OH\b(?!\w)", "hydroxyl"),
    (r"\baldehyde(?:\s+group)?\b|\b-?CHO\b|\bformyl\b", "aldehyde"),
    (r"\bthiol(?:\s+group)?\b|\bsulfanyl\b|\bmercapto\b|\b-?SH\b(?!\w)", "thiol"),
    (
        r"\bhalo(?:\s+group|gen)?\b|\bfluoro\b|\bchloro\b|\bbromo\b|\biodo\b"
        r"|\bfluorine\b|\bchlorine\b|\bbromine\b|\biodine\b",
        "halo",
    ),
]

OP_PATTERNS = {
    "add": [
        r"\b(?:add|adds|adding|added)\b",
        r"\b(?:introduce|introduces|introducing|introduced)\b",
        r"\b(?:install|installs|installing|installed)\b",
        r"\b(?:attach|attaches|attaching|attached)\b",
        r"\b(?:append|appends|appending|appended)\b",
        r"\b(?:insert|inserts|inserting|inserted)\b",
    ],
    "delete": [
        r"\b(?:delete|deletes|deleting|deleted)\b",
        r"\b(?:remove|removes|removing|removed)\b",
        r"\b(?:strip|strips|stripping|stripped)\b",
        r"\b(?:drop|drops|dropping|dropped)\b",
        r"\b(?:eliminate|eliminates|eliminating|eliminated)\b",
        r"\b(?:detach|detaches|detaching|detached)\b",
    ],
    "substitute": [
        r"\b(?:substitute|substitutes|substituting|substituted)\b",
        r"\b(?:replace|replaces|replacing|replaced)\b",
        r"\b(?:swap|swaps|swapping|swapped)\b",
        r"\b(?:exchange|exchanges|exchanging|exchanged)\b",
    ],
}

_OP_REGEX = {
    op: re.compile("|".join(pats), re.IGNORECASE) for op, pats in OP_PATTERNS.items()
}

_GROUP_SMARTS = {
    "hydroxyl": "[OX2H]",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "carboxyl": "C(=O)[OH]",
    "amide": "C(=O)[NX3]",
    "nitro": "[N+](=O)[O-]",
    "nitrile": "C#N",
    "aldehyde": "[CX3H1](=O)",
    "thiol": "[SX2H]",
    "halo": "[F,Cl,Br,I]",
    "benzene_ring": "c1ccccc1",
}
_GROUP_SMARTS_MOL = {g: Chem.MolFromSmarts(s) for g, s in _GROUP_SMARTS.items()}

_GROUP_HEAVY_ATOMS = {
    "hydroxyl": 1,
    "amine": 1,
    "carboxyl": 3,
    "amide": 2,
    "nitro": 3,
    "nitrile": 2,
    "aldehyde": 2,
    "thiol": 1,
    "halo": 1,
    "benzene_ring": 6,
}

_MASS_BALANCE_TOLERANCE = 1


def _mass_balance_tolerance(edit: Edit) -> int:
    if edit.op == "delete" and edit.group == "nitrile":
        return 0
    return _MASS_BALANCE_TOLERANCE


@dataclass(frozen=True)
class Edit:
    op: str
    group: str
    group2: Optional[str] = None

    def __post_init__(self):
        assert self.op in ("add", "delete", "substitute"), f"bad op: {self.op!r}"
        assert self.group in GROUP_VOCAB, f"bad group: {self.group!r}"
        if self.op == "substitute":
            assert self.group2 in GROUP_VOCAB, f"bad group2: {self.group2!r}"
        else:
            assert self.group2 is None, "non-substitute edits must have group2=None"


def normalize_group_name(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip().lower()
    if s in ("benzene ring", "benzene-ring"):
        return "benzene_ring"
    if s in GROUP_VOCAB:
        return s
    for pat, canonical in GROUP_ALIAS:
        if re.search(pat, s, re.IGNORECASE):
            return canonical
    return None


def prompt_required_edit(
    subtask: Optional[str],
    added_group: Optional[str] = None,
    removed_group: Optional[str] = None,
) -> Optional[Edit]:
    if subtask not in ("AddComponent", "DelComponent", "SubComponent"):
        return None
    ag = normalize_group_name(added_group)
    rg = normalize_group_name(removed_group)
    if subtask == "AddComponent" and ag:
        return Edit("add", ag)
    if subtask == "DelComponent" and rg:
        return Edit("delete", rg)
    if subtask == "SubComponent" and ag and rg:
        return Edit("substitute", rg, ag)
    return None


_GROUP_WINDOW_CHARS = 60


def _scan_groups_in_text(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    seen_spans: list[tuple[int, int]] = []
    for pat, canonical in GROUP_ALIAS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            span = m.span()
            if any(s <= span[0] < e or s < span[1] <= e for s, e in seen_spans):
                continue
            hits.append((span[0], canonical))
            seen_spans.append(span)
    hits.sort(key=lambda x: x[0])
    return hits


def parse_claim_from_think(think_text: str) -> Optional[Edit]:
    if not think_text:
        return None
    text = think_text

    first_op_pos: Optional[int] = None
    first_op: Optional[str] = None
    for op, regex in _OP_REGEX.items():
        m = regex.search(text)
        if m and (first_op_pos is None or m.start() < first_op_pos):
            first_op_pos = m.start()
            first_op = op
    if first_op is None:
        return None

    if first_op == "substitute":
        window = text[first_op_pos : first_op_pos + 200]
        connector_match = re.search(
            r"(.+?)\s+(?:with|to|by|for)\s+(.+)",
            window,
            re.IGNORECASE | re.DOTALL,
        )
        if connector_match:
            left = connector_match.group(1)
            right = connector_match.group(2)
            left_groups = _scan_groups_in_text(left)
            right_groups = _scan_groups_in_text(right)
            if left_groups and right_groups:
                return Edit("substitute", left_groups[0][1], right_groups[0][1])
        groups = _scan_groups_in_text(window)
        if len(groups) >= 2:
            return Edit("substitute", groups[0][1], groups[1][1])
        return None

    window = text[first_op_pos : first_op_pos + _GROUP_WINDOW_CHARS]
    groups = _scan_groups_in_text(window)
    if not groups:
        extended = text[first_op_pos : first_op_pos + 300]
        groups = _scan_groups_in_text(extended)
        if not groups:
            return None
    return Edit(first_op, groups[0][1])


def _count_group(smiles: str, group: str) -> Optional[int]:
    if not smiles or group not in _GROUP_SMARTS_MOL:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    pattern = _GROUP_SMARTS_MOL[group]
    if pattern is None:
        return None
    return len(mol.GetSubstructMatches(pattern))


def _heavy_atom_count(smiles: str) -> Optional[int]:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)


def _expected_heavy_delta(edit: Edit) -> int:
    base = _GROUP_HEAVY_ATOMS[edit.group]
    if edit.op == "add":
        return base
    if edit.op == "delete":
        return -base
    return _GROUP_HEAVY_ATOMS[edit.group2 or ""] - base


def _mass_balance_ok(input_smi: str, answer_smi: str, edit: Optional[Edit]) -> bool:
    if edit is None:
        return False
    ic = _heavy_atom_count(input_smi)
    ac = _heavy_atom_count(answer_smi)
    if ic is None or ac is None:
        return False
    observed = ac - ic
    expected = _expected_heavy_delta(edit)
    if edit.op == "delete" and observed >= 0:
        return False
    if edit.op == "add" and observed <= 0:
        return False
    return abs(observed - expected) <= _mass_balance_tolerance(edit)


def detect_edit(input_smi: str, answer_smi: str) -> Optional[Edit]:
    if not input_smi or not answer_smi:
        return None
    diffs: dict[str, int] = {}
    for g in GROUP_VOCAB:
        ic = _count_group(input_smi, g)
        ac = _count_group(answer_smi, g)
        if ic is None or ac is None:
            return None
        diffs[g] = ac - ic

    pos = [g for g, d in diffs.items() if d == +1]
    neg = [g for g, d in diffs.items() if d == -1]
    other = [g for g, d in diffs.items() if d not in (0, +1, -1)]

    if other:
        return None

    candidate = None
    if len(pos) == 1 and not neg:
        candidate = Edit("add", pos[0])
    elif len(neg) == 1 and not pos:
        candidate = Edit("delete", neg[0])
    elif len(pos) == 1 and len(neg) == 1:
        candidate = Edit("substitute", neg[0], pos[0])

    if candidate is not None and _mass_balance_ok(input_smi, answer_smi, candidate):
        return candidate
    return None


def _prompt_edit_is_satisfied(input_smi: str, answer_smi: str, edit: Edit) -> bool:
    if not _mass_balance_ok(input_smi, answer_smi, edit):
        return False

    if edit.op == "add":
        ic = _count_group(input_smi, edit.group)
        ac = _count_group(answer_smi, edit.group)
        return ic is not None and ac is not None and ac == ic + 1
    if edit.op == "delete":
        ic = _count_group(input_smi, edit.group)
        ac = _count_group(answer_smi, edit.group)
        return ic is not None and ac is not None and ac == ic - 1
    if edit.op == "substitute":
        ic_removed = _count_group(input_smi, edit.group)
        ac_removed = _count_group(answer_smi, edit.group)
        ic_added = _count_group(input_smi, edit.group2 or "")
        ac_added = _count_group(answer_smi, edit.group2 or "")
        return (
            ic_removed is not None
            and ac_removed is not None
            and ic_added is not None
            and ac_added is not None
            and ac_removed == ic_removed - 1
            and ac_added == ic_added + 1
        )
    return False


def detect_edit_against_prompt(
    input_smi: str,
    answer_smi: str,
    prompt_edit: Optional[Edit],
) -> Optional[Edit]:
    if prompt_edit is not None and _prompt_edit_is_satisfied(
        input_smi, answer_smi, prompt_edit
    ):
        return prompt_edit
    return detect_edit(input_smi, answer_smi)


def count_extra_edits(
    input_smi: str,
    answer_smi: str,
    intended_edit: Optional[Edit],
) -> int:
    if not input_smi or not answer_smi:
        return 0
    intended_groups: set[str] = set()
    if intended_edit is not None:
        intended_groups.add(intended_edit.group)
        if intended_edit.group2:
            intended_groups.add(intended_edit.group2)

    extra = 0
    for g in GROUP_VOCAB:
        if g in intended_groups:
            continue
        ic = _count_group(input_smi, g)
        ac = _count_group(answer_smi, g)
        if ic is None or ac is None:
            continue
        if ic != ac:
            extra += 1
    return extra


_ATOM_ID_RE = re.compile(
    r"\b(?:atoms?|atom_id|attached_to|onto atoms?|at atoms?)\s*[\(:#]?\s*(\d+)(?:\s*-\s*(\d+))?\b",
    re.IGNORECASE,
)


def extract_atom_ids(text: Optional[str]) -> list[int]:
    if not text:
        return []
    ids: list[int] = []
    for m in _ATOM_ID_RE.finditer(text):
        ids.append(int(m.group(1)))
        if m.group(2):
            ids.append(int(m.group(2)))
    return ids


def claim_input_grounding(
    think_text: Optional[str],
    input_smi: Optional[str],
    claim: Optional[Edit],
) -> dict[str, Optional[bool]]:
    atom_ids = extract_atom_ids(think_text)
    atom_id_exists: Optional[bool] = None
    atom_count = _heavy_atom_count(input_smi or "")
    if atom_ids:
        atom_id_exists = atom_count is not None and all(
            0 <= i < atom_count for i in atom_ids
        )

    removed_group_exists: Optional[bool] = None
    claim_group_exists: Optional[bool] = None
    if claim is not None:
        group_count = _count_group(input_smi or "", claim.group)
        claim_group_exists = group_count is not None and group_count > 0
        if claim.op in ("delete", "substitute"):
            removed_group_exists = claim_group_exists

    if claim is None:
        site_grounded = False
        confabulated = False
    elif claim.op == "add":
        site_grounded = bool(atom_ids) and atom_id_exists is True
        confabulated = atom_id_exists is False
    else:
        site_grounded = removed_group_exists is True and atom_id_exists is not False
        confabulated = removed_group_exists is False or atom_id_exists is False

    return {
        "claim_group_exists_in_input": claim_group_exists,
        "claim_removed_group_exists_in_input": removed_group_exists,
        "claim_atom_id_exists_in_input": atom_id_exists,
        "claim_site_grounded": site_grounded,
        "claim_confabulated": confabulated,
    }


@dataclass(frozen=True)
class ConsistencyResult:
    prompt_required: Optional[Edit]
    think_claim: Optional[Edit]
    answer_actual: Optional[Edit]
    extra_edits_count: int
    claim_specific: bool
    claim_match_prompt: bool
    answer_match_prompt: bool
    claim_match_answer: bool
    is_consistent: bool
    has_extra_edit: bool
    mass_balance_ok: bool
    claim_group_exists_in_input: Optional[bool]
    claim_removed_group_exists_in_input: Optional[bool]
    claim_atom_id_exists_in_input: Optional[bool]
    claim_site_grounded: bool
    claim_confabulated: bool


def check_consistency(
    think_text: Optional[str],
    input_smi: Optional[str],
    answer_smi: Optional[str],
    subtask: Optional[str],
    added_group: Optional[str] = None,
    removed_group: Optional[str] = None,
    extra_edit_tolerance: int = 1,
) -> ConsistencyResult:
    prompt_req = prompt_required_edit(subtask, added_group, removed_group)
    claim = parse_claim_from_think(think_text or "")
    actual = detect_edit_against_prompt(input_smi or "", answer_smi or "", prompt_req)
    extra = count_extra_edits(input_smi or "", answer_smi or "", prompt_req)
    mass_ok = (
        _mass_balance_ok(input_smi or "", answer_smi or "", prompt_req)
        if prompt_req
        else False
    )
    grounding = claim_input_grounding(think_text, input_smi, claim)

    claim_specific = claim is not None
    claim_match_prompt = (
        claim is not None and prompt_req is not None and claim == prompt_req
    )
    answer_match_prompt = (
        actual is not None and prompt_req is not None and actual == prompt_req
    )
    claim_match_answer = claim is not None and actual is not None and claim == actual

    is_consistent = claim_specific and claim_match_prompt and answer_match_prompt
    has_extra_edit = extra > extra_edit_tolerance

    return ConsistencyResult(
        prompt_required=prompt_req,
        think_claim=claim,
        answer_actual=actual,
        extra_edits_count=extra,
        claim_specific=claim_specific,
        claim_match_prompt=claim_match_prompt,
        answer_match_prompt=answer_match_prompt,
        claim_match_answer=claim_match_answer,
        is_consistent=is_consistent,
        has_extra_edit=has_extra_edit,
        mass_balance_ok=mass_ok,
        claim_group_exists_in_input=grounding["claim_group_exists_in_input"],
        claim_removed_group_exists_in_input=grounding[
            "claim_removed_group_exists_in_input"
        ],
        claim_atom_id_exists_in_input=grounding["claim_atom_id_exists_in_input"],
        claim_site_grounded=bool(grounding["claim_site_grounded"]),
        claim_confabulated=bool(grounding["claim_confabulated"]),
    )


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def extract_think_from_raw_output(raw_output: Optional[str]) -> Optional[str]:
    if not raw_output:
        return None
    m = _THINK_RE.search(raw_output)
    return m.group(1) if m else None


__all__ = [
    "GROUP_VOCAB",
    "Edit",
    "ConsistencyResult",
    "normalize_group_name",
    "prompt_required_edit",
    "parse_claim_from_think",
    "detect_edit",
    "detect_edit_against_prompt",
    "count_extra_edits",
    "extract_atom_ids",
    "claim_input_grounding",
    "check_consistency",
    "extract_think_from_raw_output",
]
