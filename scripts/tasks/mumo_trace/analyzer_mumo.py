from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.*")


_HERE = Path(__file__).resolve().parent
_TASKS = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_TASKS) not in sys.path:
    sys.path.insert(0, str(_TASKS))

from site_motif_trace.analyzer import (
    MoleculeDiff,
    DIFF_GROUPS,
    HALOGENS,
    POLAR_GROUPS,
    REFRACTIVE_GROUPS,
    mol_from_smiles,
    group_counts,
    chemically_filtered_group_counts,
    heavy_atom_count,
    heteroatom_count,
    ring_count,
    aromatic_ring_count,
    hba,
    hbd,
    safe_descriptors,
    edited_atoms_via_mcs,
    display_group,
)

from spec import (
    MumoMoleculeDiff,
    ParsedDirective,
    PropertyBuckets,
    SHORT_TASK,
    TASK_TO_REQUESTED,
    TRAIN_EVAL_AUDIT_PROPS,
    MONITORED_ONLY_PROPS,
    ALL_TRACKED_PROPS,
    EVALUATOR_PRESENT_PROPS_TEST_BY_TASK,
    PROPERTY_LONGNAME_MAP,
    DISJOINT_COMPONENT_THRESHOLD,
)


_LONG_NAMES_BY_LEN = sorted(PROPERTY_LONGNAME_MAP.keys(), key=len, reverse=True)
_DIRECTIVE_RE = re.compile(
    r"(increase|decrease)\s+("
    + "|".join(re.escape(n) for n in _LONG_NAMES_BY_LEN)
    + r")",
    re.IGNORECASE,
)
_LONGNAME_LC_MAP = {k.lower(): v for k, v in PROPERTY_LONGNAME_MAP.items()}


def parse_mumo_instruction(text: str, expected_task: str) -> ParsedDirective:
    if "Adjust:" not in text:
        raise ValueError("instruction missing 'Adjust:' anchor")
    tail = text.split("Adjust:", 1)[1]
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _DIRECTIVE_RE.finditer(tail):
        direction = m.group(1).lower()
        short = _LONGNAME_LC_MAP.get(m.group(2).lower())
        if short is None:
            raise ValueError(f"unmapped property longname: {m.group(2)!r}")
        if short in seen:
            continue
        seen.add(short)
        parsed.append((short, direction))
    if len(parsed) != 3:
        raise ValueError(
            f"expected 3 directives, parsed {len(parsed)}: {parsed} "
            f"(tail starts: {tail[:120]!r})"
        )
    requested = tuple(s for s, _ in parsed)
    directions = tuple(d for _, d in parsed)
    assert all(d == "increase" for d in directions), (
        f"v1 expects all-increase, got {directions}"
    )
    expected_set = set(expected_task.split("+"))
    assert set(requested) == expected_set, (
        f"task mismatch: parsed {set(requested)} vs expected {expected_set}"
    )
    return ParsedDirective(
        task=expected_task,
        requested_props=requested,
        directions=directions,
    )


def classify_properties(task: str, metadata_props: dict[str, dict]) -> PropertyBuckets:
    for p in ALL_TRACKED_PROPS:
        if p not in metadata_props:
            raise KeyError(
                f"row metadata missing required prop {p!r}; "
                f"have {sorted(metadata_props.keys())}"
            )
    metadata_changes = {
        p: float(metadata_props[p]["change"]) for p in ALL_TRACKED_PROPS
    }
    requested = TASK_TO_REQUESTED[task]
    target_verified = tuple(
        p for p in TRAIN_EVAL_AUDIT_PROPS if metadata_changes[p] > 0
    )
    eval_risk = tuple(p for p in TRAIN_EVAL_AUDIT_PROPS if p not in target_verified)
    side = tuple(p for p in TRAIN_EVAL_AUDIT_PROPS if p not in requested)
    inference_hard = EVALUATOR_PRESENT_PROPS_TEST_BY_TASK[task]
    return PropertyBuckets(
        requested_props=requested,
        train_audit_props=TRAIN_EVAL_AUDIT_PROPS,
        monitored_only_props=MONITORED_ONLY_PROPS,
        train_audit_side_props=side,
        target_verified_props=target_verified,
        eval_risk_props=eval_risk,
        inference_hard_check_props=inference_hard,
        metadata_changes=metadata_changes,
    )


def _connected_components_within(mol: Chem.Mol, atoms: set[int]) -> int:
    if not atoms:
        return 0
    remaining = set(atoms)
    count = 0
    while remaining:
        start = next(iter(remaining))
        count += 1
        stack = [start]
        while stack:
            a = stack.pop()
            if a not in remaining:
                continue
            remaining.discard(a)
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                nb_idx = nb.GetIdx()
                if nb_idx in remaining:
                    stack.append(nb_idx)
    return count


def count_disjoint_changed_components(
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    in_changed_atoms: set[int],
    tgt_changed_atoms: set[int],
) -> int:
    return max(
        _connected_components_within(in_mol, set(in_changed_atoms)),
        _connected_components_within(tgt_mol, set(tgt_changed_atoms)),
    )


def classify_structural_mode(disjoint_components: int) -> str:
    if disjoint_components > DISJOINT_COMPONENT_THRESHOLD:
        return "composite"
    return "single_region"


def classify_property_mode(
    requested_props: tuple[str, ...],
    side_scored_props: tuple[str, ...],
    metadata_changes: dict[str, float],
    dominant_motif: str | None,
    structural_mode: str,
    proxy_supports_all: bool,
) -> str:
    if any(metadata_changes[p] < 0 for p in side_scored_props):
        return "regressive_tradeoff"
    if any(metadata_changes[p] == 0 for p in side_scored_props):
        return "balanced_tradeoff"
    all_audit_up = all(metadata_changes[p] > 0 for p in TRAIN_EVAL_AUDIT_PROPS)
    if (
        all_audit_up
        and structural_mode == "single_region"
        and proxy_supports_all
        and dominant_motif is not None
        and dominant_motif != "composite_edit"
    ):
        return "synergy"
    return "balanced_tradeoff"


def _per_prop_proxy_vote(prop: str, motif: str | None, deltas: dict[str, float]) -> int:
    polar = deltas.get("polar_proxy_delta", 0.0)
    halo = deltas.get("halogen_count_delta", 0.0)
    arom = deltas.get("aromatic_ring_delta", 0.0)
    hbd_d = deltas.get("hbd_delta", 0.0)
    amine_in_tgt = deltas.get("amine_count_in_target", 0.0)

    if prop == "bbbp":
        lipo_pos = (polar < 0) or (halo > 0) or (arom > 0)
        lipo_neg = polar > 0 and hbd_d > 0
        if lipo_pos and not lipo_neg:
            return 1
        if lipo_neg and not lipo_pos:
            return -1
        return 0

    if prop == "plogp":
        delta = deltas.get("plogp_delta", 0.0)
        lipo_pos = (polar < 0) or (halo > 0) or (arom > 0)
        lipo_neg = (polar > 0) or (halo < 0) or (arom < 0)
        if delta > 0 and lipo_pos:
            return 1
        if delta < 0 and lipo_neg:
            return -1
        return 0

    if prop == "qed":
        delta = deltas.get("qed_delta", 0.0)
        if delta > 0:
            return 1
        if delta < 0:
            return -1
        return 0

    if prop == "drd2":
        if arom > 0 and amine_in_tgt >= 1:
            return 1
        if arom < 0 and amine_in_tgt == 0:
            return -1
        return 0

    return 0


def proxy_supports_requested_directions(
    dominant_motif: str | None,
    requested_props: tuple[str, ...],
    deltas: dict[str, float],
) -> bool:
    if dominant_motif is None or dominant_motif == "composite_edit":
        return False
    return all(
        _per_prop_proxy_vote(p, dominant_motif, deltas) > 0 for p in requested_props
    )


def _build_base_diff(
    in_smi: str, tgt_smi: str, task_tag: str
) -> tuple[MoleculeDiff, Chem.Mol | None, Chem.Mol | None]:
    diff = MoleculeDiff(task=task_tag, input_smiles=in_smi, target_smiles=tgt_smi)
    in_mol = mol_from_smiles(in_smi)
    tgt_mol = mol_from_smiles(tgt_smi)
    if in_mol is None or tgt_mol is None:
        diff.notes.append("smiles_parse_failure")
        diff.site_grounding_status = "ambiguous"
        diff.chemistry_label_confidence = "low"
        diff.chemistry_label_issue = "input or target smiles failed to parse"
        return diff, in_mol, tgt_mol

    diff.in_groups = group_counts(in_mol)
    diff.tgt_groups = group_counts(tgt_mol)
    diff.group_delta = {g: diff.tgt_groups[g] - diff.in_groups[g] for g in DIFF_GROUPS}

    diff.heavy_atom_delta = heavy_atom_count(tgt_mol) - heavy_atom_count(in_mol)
    diff.heteroatom_delta = heteroatom_count(tgt_mol) - heteroatom_count(in_mol)
    diff.ring_count_delta = ring_count(tgt_mol) - ring_count(in_mol)
    diff.aromatic_ring_delta = aromatic_ring_count(tgt_mol) - aromatic_ring_count(
        in_mol
    )
    diff.hba_delta = hba(tgt_mol) - hba(in_mol)
    diff.hbd_delta = hbd(tgt_mol) - hbd(in_mol)

    in_props = safe_descriptors(in_mol)
    tgt_props = safe_descriptors(tgt_mol)
    diff.logp_delta = tgt_props["logp"] - in_props["logp"]
    diff.mr_delta = tgt_props["mr"] - in_props["mr"]
    diff.qed_delta = tgt_props["qed"] - in_props["qed"]

    try:
        mcs = rdFMCS.FindMCS(
            [in_mol, tgt_mol],
            timeout=2,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
        )
        diff.mcs_atoms = mcs.numAtoms if mcs.numAtoms else 0
    except Exception:
        diff.mcs_atoms = 0
    diff.removed_atom_count = max(0, heavy_atom_count(in_mol) - diff.mcs_atoms)
    diff.added_atom_count = max(0, heavy_atom_count(tgt_mol) - diff.mcs_atoms)
    diff.chemistry_label_confidence = "high"
    return diff, in_mol, tgt_mol


def _joint_alignment_score(
    group: str, delta: int, requested_props: tuple[str, ...]
) -> int:
    if delta == 0:
        return 0
    is_drop = delta < 0
    score = 0
    for p in requested_props:
        if p in ("bbbp", "plogp"):
            if group in POLAR_GROUPS:
                score += 3 if is_drop else -3
            elif group in REFRACTIVE_GROUPS:
                score += 2 if not is_drop else -2
            elif group == "benzene_ring":
                score += 2 if not is_drop else -2
        elif p == "qed":
            score += 1
        elif p == "drd2":
            if group == "benzene_ring":
                score += 2 if not is_drop else -2
            elif group == "amine":
                score += 1 if not is_drop else -1
    return score


def _resolve_dominant_motif_mumo(
    base: MoleculeDiff,
    requested_props: tuple[str, ...],
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
) -> tuple[str | None, int]:
    in_strict = chemically_filtered_group_counts(in_mol)
    tgt_strict = chemically_filtered_group_counts(tgt_mol)
    candidates: list[tuple[str, int]] = []
    for g, lenient_d in base.group_delta.items():
        if lenient_d == 0:
            continue
        strict_d = tgt_strict.get(g, 0) - in_strict.get(g, 0)
        if (
            g in {"sulfide", "thioether", "amine", "sulfone", "sulfoxide", "hydroxyl"}
            and strict_d == 0
        ):
            continue
        d_use = (
            strict_d
            if g
            in {"sulfide", "thioether", "amine", "sulfone", "sulfoxide", "hydroxyl"}
            else lenient_d
        )
        if d_use == 0:
            continue
        candidates.append((g, d_use))
    if not candidates:
        return "composite_edit", 0
    scored = [
        (_joint_alignment_score(g, d, requested_props), abs(d), g, d)
        for g, d in candidates
    ]
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    best_score, _, g, d = scored[0]
    if best_score <= 0:
        return "composite_edit", 0
    return g, d


def _compute_deltas_dict(
    base: MoleculeDiff,
    metadata_changes: dict[str, float],
    tgt_mol: Chem.Mol,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in ALL_TRACKED_PROPS:
        out[f"{p}_delta"] = float(metadata_changes[p])
    out["heavy_atom_delta"] = float(base.heavy_atom_delta)
    out["aromatic_ring_delta"] = float(base.aromatic_ring_delta)
    out["ring_count_delta"] = float(base.ring_count_delta)
    out["hba_delta"] = float(base.hba_delta)
    out["hbd_delta"] = float(base.hbd_delta)
    out["halogen_count_delta"] = float(
        sum(base.group_delta.get(h, 0) for h in HALOGENS)
    )
    out["polar_proxy_delta"] = float(base.hba_delta + base.hbd_delta)
    out["amine_count_in_target"] = float(
        chemically_filtered_group_counts(tgt_mol).get("amine", 0)
    )
    return out


def _per_requested_sar(
    requested_props: tuple[str, ...],
    motif: str | None,
    deltas: dict[str, float],
) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in requested_props:
        delta = deltas.get(f"{p}_delta", 0.0)
        if motif is None or motif == "composite_edit":
            out[p] = (
                f"{p}: target metadata shows {delta:+.3f}; "
                f"composite edit — no single motif explains the shift"
            )
            continue
        vote = _per_prop_proxy_vote(p, motif, deltas)
        motif_label = display_group(motif)
        if vote > 0:
            out[p] = (
                f"{p}: target metadata shows {delta:+.3f}; "
                f"the dominant edit ({motif_label}) shifts polarity / "
                f"aromaticity in a direction consistent with +{p}"
            )
        elif vote < 0:
            out[p] = (
                f"{p}: target metadata shows {delta:+.3f} but the dominant "
                f"edit ({motif_label}) shifts in the opposite direction; "
                f"the metadata change likely comes from a non-motif effect"
            )
        else:
            out[p] = (
                f"{p}: target metadata shows {delta:+.3f}; "
                f"structural support from the dominant edit "
                f"({motif_label}) is inconclusive"
            )
    return out


_MONITORED_SUFFIX = "monitored, not evaluator-checked"
_TRAIN_AUDIT_SIDE_SUFFIX = "train-audit side, not inference-checked"
_REQUESTED_SUFFIX = "requested"


def _compute_delta_lines(buckets: PropertyBuckets) -> dict[str, str]:
    out: dict[str, str] = {}
    requested = set(buckets.requested_props)
    side = set(buckets.train_audit_side_props)
    monitored = set(MONITORED_ONLY_PROPS)
    for p in TRAIN_EVAL_AUDIT_PROPS + MONITORED_ONLY_PROPS:
        change = buckets.metadata_changes[p]
        if p in requested:
            tag = _REQUESTED_SUFFIX
        elif p in monitored:
            tag = _MONITORED_SUFFIX
        elif p in side:
            tag = _TRAIN_AUDIT_SIDE_SUFFIX
        else:
            tag = ""
        suffix = f" ({tag})" if tag else ""
        out[p] = f"{change:+.3f}{suffix}"
    return out


def _row_smiles(row: dict[str, Any]) -> tuple[str, str]:
    md = row["meta-data"]
    return md["source_smiles"], md["target_smiles"]


def _quarantine_diff(
    task: str,
    short_task: str,
    parsed: ParsedDirective,
    buckets: PropertyBuckets,
    base: MoleculeDiff,
    reason: str,
) -> MumoMoleculeDiff:
    if base.chemistry_label_confidence != "low":
        base.chemistry_label_confidence = "low"
    if reason not in base.notes:
        base.notes.append(reason)
    if not base.chemistry_label_issue:
        base.chemistry_label_issue = reason
    property_mode = classify_property_mode(
        requested_props=parsed.requested_props,
        side_scored_props=buckets.train_audit_side_props,
        metadata_changes=buckets.metadata_changes,
        dominant_motif=None,
        structural_mode="composite",
        proxy_supports_all=False,
    )
    sar = {
        p: f"{p}: target metadata shows "
        f"{buckets.metadata_changes[p]:+.3f}; structural fact layer "
        f"unavailable ({reason}) — no motif claim"
        for p in parsed.requested_props
    }
    return MumoMoleculeDiff(
        base=base,
        task=task,
        short_task=short_task,
        parsed_directive=parsed,
        property_buckets=buckets,
        disjoint_components=0,
        structural_mode="composite",
        property_mode=property_mode,
        proxy_supports_all=False,
        sar_per_requested=sar,
        delta_lines=_compute_delta_lines(buckets),
    )


def analyze_mumo(row: dict[str, Any]) -> MumoMoleculeDiff:
    task = row["meta-data"]["task"]
    short_task = SHORT_TASK[task]
    parsed = parse_mumo_instruction(row["instruction"], task)
    buckets = classify_properties(task, row["meta-data"]["properties"])

    in_smi, tgt_smi = _row_smiles(row)
    base, in_mol, tgt_mol = _build_base_diff(in_smi, tgt_smi, task_tag=task)
    if in_mol is None or tgt_mol is None:
        return _quarantine_diff(
            task,
            short_task,
            parsed,
            buckets,
            base,
            reason="smiles_parse_failure",
        )

    deltas = _compute_deltas_dict(base, buckets.metadata_changes, tgt_mol)

    in_changed, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
    if not in_changed and not tgt_changed and base.heavy_atom_delta != 0:
        base.notes.append("mcs_empty_but_smiles_differ")
        return _quarantine_diff(
            task,
            short_task,
            parsed,
            buckets,
            base,
            reason="mcs_failure_no_changed_atoms",
        )
    base.edited_input_atoms = sorted(in_changed)
    base.edited_target_atoms = sorted(tgt_changed)

    dominant_motif, _dom_delta = _resolve_dominant_motif_mumo(
        base,
        parsed.requested_props,
        in_mol,
        tgt_mol,
    )
    base.target_motif = dominant_motif

    dj_components = count_disjoint_changed_components(
        in_mol,
        tgt_mol,
        in_changed,
        tgt_changed,
    )
    structural_mode = classify_structural_mode(dj_components)

    proxy_supports_all = proxy_supports_requested_directions(
        dominant_motif,
        parsed.requested_props,
        deltas,
    )

    property_mode = classify_property_mode(
        requested_props=parsed.requested_props,
        side_scored_props=buckets.train_audit_side_props,
        metadata_changes=buckets.metadata_changes,
        dominant_motif=dominant_motif,
        structural_mode=structural_mode,
        proxy_supports_all=proxy_supports_all,
    )

    sar = _per_requested_sar(parsed.requested_props, dominant_motif, deltas)
    delta_lines = _compute_delta_lines(buckets)

    return MumoMoleculeDiff(
        base=base,
        task=task,
        short_task=short_task,
        parsed_directive=parsed,
        property_buckets=buckets,
        disjoint_components=dj_components,
        structural_mode=structural_mode,
        property_mode=property_mode,
        proxy_supports_all=proxy_supports_all,
        sar_per_requested=sar,
        delta_lines=delta_lines,
    )


def _smoke(n: int = 6) -> None:
    import json

    src = "data/mumo/TRAIN_multi_prop/IND_sft_train_data_bbbp+drd2+plogp.json"
    rows = json.load(open(src))
    for i, row in enumerate(rows[:n]):
        d = analyze_mumo(row)
        print(f"== row {i} task={d.task} short={d.short_task} ==")
        print(f"  parsed_directive: {d.parsed_directive.requested_props}")
        print(
            f"  target_motif: {d.base.target_motif}  "
            f"confidence={d.base.chemistry_label_confidence}"
        )
        print(
            f"  disjoint_components={d.disjoint_components}  "
            f"structural_mode={d.structural_mode}"
        )
        print(
            f"  property_mode={d.property_mode}  "
            f"proxy_supports_all={d.proxy_supports_all}"
        )
        print(f"  target_verified_props={d.property_buckets.target_verified_props}")
        print(f"  eval_risk_props={d.property_buckets.eval_risk_props}")
        print("  delta_lines:")
        for p in TRAIN_EVAL_AUDIT_PROPS + MONITORED_ONLY_PROPS:
            print(f"    {p}: {d.delta_lines[p]}")
        print("  sar_per_requested:")
        for p in d.parsed_directive.requested_props:
            print(f"    {d.sar_per_requested[p]}")
        if d.base.notes:
            print(f"  notes: {d.base.notes}")
        print()
