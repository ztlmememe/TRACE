from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from spec import (
    ADDITIVE_PROP,
    GROUP_DIRECTION_TABLE,
    TASK_OBJECTIVE,
    TASK_PROP_NAME,
    RowMeta,
    TdcPairFacts,
)

_HUMAN = {
    "amide": "amide",
    "ester": "ester",
    "carboxyl": "carboxylic acid",
    "ketone": "ketone",
    "aldehyde": "aldehyde",
    "hydroxyl": "hydroxyl",
    "amine": "amine",
    "nitro": "nitro",
    "nitrile": "nitrile",
    "thiol": "thiol",
    "sulfide": "sulfide",
    "sulfoxide": "sulfoxide",
    "sulfone": "sulfone",
    "F": "fluorine",
    "Cl": "chlorine",
    "Br": "bromine",
    "I": "iodine",
    "benzene_ring": "benzene ring",
}


def _human(g: str) -> str:
    return _HUMAN.get(g, g.replace("_", " "))


def _a(noun: str) -> str:
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


def _grp_phrase(groups: dict[str, int]) -> str:
    parts = []
    for g, c in groups.items():
        name = _human(g)
        if g in ("F", "Cl", "Br", "I"):
            parts.append(f"{c} {name}s" if c > 1 else _a(name))
        elif g == "benzene_ring":
            parts.append(f"{c} benzene rings" if c > 1 else "a benzene ring")
        else:
            parts.append(f"{c} {name} groups" if c > 1 else f"{_a(name)} group")
    return ", ".join(parts)


def _ucfirst(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _objective(f: TdcPairFacts) -> str:
    return f"Objective: {_ucfirst(TASK_OBJECTIVE[f.task])} (single-property redesign)."


def _source_facts(f: TdcPairFacts) -> str:
    bits = [f"{f.ha_source} heavy atoms"]
    if f.formal_charge_source != 0:
        bits.append(f"net formal charge {f.formal_charge_source:+d}")
    bits.append(f"{TASK_PROP_NAME[f.task]} {f.prop_value_source:g}")
    return "Source structural facts: " + "; ".join(bits) + "."


_PHARM_VERB = {"retained": "retains the ", "formed": "introduces the "}

_BASICITY_HUMAN = {
    "aliphatic_amine": "aliphatic amine",
    "amidine": "amidine/guanidine",
    "anilinium": "aniline",
    "pyridinium": "pyridine",
    "acylammonium": "acylamino group",
    "mixed": "amine",
    "other": "cationic group",
}

_ACIDITY_HUMAN = {
    "carboxylate": "carboxylate",
    "sulfonate": "sulfonate",
    "phenolate": "phenolate",
    "mixed": "anionic group",
    "other": "anionic group",
}


def _is_anionic_change(f: TdcPairFacts) -> bool:
    return f.charge_change_sign == "anionic"


def _charge_label(f: TdcPairFacts) -> str:
    if _is_anionic_change(f):
        return _ACIDITY_HUMAN.get(f.charge_acidity_class, "anionic group")
    return _BASICITY_HUMAN.get(f.charge_basicity_class, "cationic group")


def _charge_sign_word(f: TdcPairFacts) -> str:
    return "anionic" if _is_anionic_change(f) else "cationic"


def _phys_protonation_note(f: TdcPairFacts) -> str:
    if _is_anionic_change(f):
        if f.deprotonated_at_phys_pH:
            return f"a {_charge_label(f)}, deprotonated at physiological pH"
        return (
            f"{_a(_charge_label(f))} drawn deprotonated; largely neutral at "
            f"physiological pH, so the calculated value is for the form as represented"
        )
    if f.protonated_at_phys_pH:
        return f"a protonated {_charge_label(f)}, ionized at physiological pH"
    return (
        f"{_a(_charge_label(f))} drawn protonated; largely neutral at "
        f"physiological pH, so the calculated value is for the form as represented"
    )


def _target_facts(f: TdcPairFacts) -> str:
    bits = [f"{f.ha_target} heavy atoms ({f.ha_delta:+d})"]
    bits.append(
        "core scaffold changed" if f.murcko_changed else "core scaffold retained"
    )
    if f.lost_groups:
        bits.append(f"removed {_grp_phrase(f.lost_groups)}")
    if f.gained_groups:
        bits.append(f"added {_grp_phrase(f.gained_groups)}")
    if f.charge_change_mode in ("removal", "mixed"):
        bits.append(
            f"removed {_a(_charge_sign_word(f))} fragment ({_a(_charge_label(f))}; "
            f"Δcharge {f.formal_charge_delta:+d})"
        )
    elif f.charge_change_mode == "deprotonation":
        verb = "deprotonated" if _is_anionic_change(f) else "neutralized"
        bits.append(
            f"the {_charge_label(f)} is {verb} in place "
            f"(Δcharge {f.formal_charge_delta:+d})"
        )
    elif f.formal_charge_delta != 0:
        bits.append(f"net formal charge change {f.formal_charge_delta:+d}")
    if (
        f.task == "drd2"
        and f.pharmacophore_status in _PHARM_VERB
        and f.pharmacophore_names
    ):
        bits.append(
            _PHARM_VERB[f.pharmacophore_status]
            + " / ".join(f.pharmacophore_names)
            + " D2 pharmacophore"
        )
    return "Target structural facts: " + "; ".join(bits) + "."


_QED_COMP_HUMAN = {
    "MW": "molecular weight",
    "ALOGP": "ALogP lipophilicity",
    "AROM": "aromatic ring count",
    "ALERTS": "structural-alert count",
}


def _join_plain(phrases: list[str]) -> str:
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


_N3_HA_THRESHOLD = 10
_N3_DISTINCT_GROUPS_MAX = 2
_N3B_DELTA_THRESHOLD = 4.0


def _property_evidence_additive(f: TdcPairFacts) -> str:
    table = GROUP_DIRECTION_TABLE[f.task]
    sup_removals = {g: c for g, c in f.lost_groups.items() if table.get(g, 0) == -1}
    sup_additions = {g: c for g, c in f.gained_groups.items() if table.get(g, 0) == +1}
    opp_additions = {g: c for g, c in f.gained_groups.items() if table.get(g, 0) == -1}
    opp_removals = {g: c for g, c in f.lost_groups.items() if table.get(g, 0) == +1}

    clauses = []
    if sup_removals:
        clauses.append(f"removing {_grp_phrase(sup_removals)}")
    if sup_additions:
        clauses.append(f"adding {_grp_phrase(sup_additions)}")
    sign = _charge_sign_word(f)
    if f.charge_change_mode in ("removal", "mixed"):
        clauses.append(f"removing the {sign} fragment ({_phys_protonation_note(f)})")
    elif f.charge_change_mode == "deprotonation":
        clauses.append(f"neutralizing the {sign} center ({_phys_protonation_note(f)})")

    prop = TASK_PROP_NAME[f.task]
    mech = "lowers polar/ionic burden and raises lipophilicity"
    if clauses:
        chain = f"{_join_clauses(clauses)} {mech}, which raises {prop}"
    else:
        chain = f"the scaffold-level redesign shifts the molecule toward higher {prop}"

    opp_clauses = []
    if opp_additions:
        opp_clauses.append(f"adding {_grp_phrase(opp_additions)}")
    if opp_removals:
        opp_clauses.append(f"removing {_grp_phrase(opp_removals)}")
    if opp_clauses:
        chain += (
            f"; opposing changes ({_join_plain(opp_clauses)}) raise polarity "
            f"but are outweighed by the net redesign"
        )

    distinct_groups = len(f.gained_groups) + len(f.lost_groups)
    if (
        abs(f.ha_delta) >= _N3_HA_THRESHOLD
        and distinct_groups <= _N3_DISTINCT_GROUPS_MAX
    ):
        chain += (
            f"; core scaffold rebuilt (Δheavy {f.ha_delta:+d}), "
            f"functional-group accounting is partial"
        )
    elif (
        f.signed_delta >= _N3B_DELTA_THRESHOLD
        and distinct_groups <= _N3_DISTINCT_GROUPS_MAX
        and f.formal_charge_delta == 0
    ):
        chain += (
            "; the calculated gain is large relative to the captured group "
            "changes, so functional-group accounting is partial"
        )

    return (
        f"Property evidence: {chain}. Calculated {prop} "
        f"{f.prop_value_source:g} -> {f.prop_value_target:g} "
        f"(delta {f.signed_delta:+g}) confirms the direction."
    )


_N5_DI_DROP_THRESHOLD = 0.2


def _property_evidence_component(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    comps = f.qed_components or {}
    improved = [c for c in comps if comps[c].get("d_improved")]
    parts = [
        f"{_QED_COMP_HUMAN[c]} desirability "
        f"(raw {comps[c]['source']:g} -> {comps[c]['target']:g})"
        for c in improved
    ]
    if parts:
        body = "this redesign improves its " + ", ".join(parts)
    else:
        body = "this redesign rebalances size, lipophilicity and alert load"

    dropped = [
        c
        for c in comps
        if not comps[c].get("d_improved")
        and (comps[c].get("d_source", 0.0) - comps[c].get("d_target", 0.0))
        > _N5_DI_DROP_THRESHOLD
    ]
    tradeoff = ""
    if dropped:
        names = _join_plain([f"{_QED_COMP_HUMAN[c]} desirability" for c in dropped])
        tradeoff = f", at some cost to {names}; net {prop} rises"

    return (
        f"Property evidence: {prop} is a composite drug-likeness score; "
        f"{body}{tradeoff}. Calculated {prop} {f.prop_value_source:g} -> "
        f"{f.prop_value_target:g} (delta {f.signed_delta:+g}) confirms the direction."
    )


def _property_evidence_oracle(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    names = " / ".join(f.pharmacophore_names)
    if f.pharmacophore_status == "retained" and f.pharmacophore_names:
        motif = f"the redesign reorganizes the scaffold around the retained {names} D2 motif"
    elif f.pharmacophore_status == "formed" and f.pharmacophore_names:
        motif = f"the redesign builds in the {names} D2 motif"
    elif f.pharmacophore_status == "lost" and f.pharmacophore_names_source:
        src_names = " / ".join(f.pharmacophore_names_source)
        motif = (
            f"the source {src_names} D2 pharmacophore is not retained, yet "
            f"the classifier nevertheless scores the target higher"
        )
    else:
        motif = "the redesign reorganizes the scaffold toward an active chemotype"
    return (
        f"Property evidence: {prop} is a whole-molecule pharmacophore property, "
        f"not a sum of individual group contributions; {motif}. The "
        f"{f.oracle_name} classifier scores the target {f.prop_value_target:g} vs "
        f"the source {f.prop_value_source:g} (delta {f.signed_delta:+g}) — the "
        f"evidence for the gain."
    )


def _summary(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    hop = "scaffold redesign" if f.murcko_changed else "scaffold decoration"
    return (
        f"Summary: a {hop} that lifts {prop} "
        f"{f.prop_value_source:g} -> {f.prop_value_target:g}."
    )


_CHECKS_MODE_WORD = {
    "additive": "additive group/charge",
    "component": "QED-component desirability",
    "oracle": "whole-molecule oracle",
}


def _checks(f: TdcPairFacts) -> str:
    from spec import ADDITIVE_PROP

    prop = TASK_PROP_NAME[f.task]
    mode = ADDITIVE_PROP[f.task]
    mode_word = _CHECKS_MODE_WORD[mode]
    num_bits = [f"the heavy-atom change ({f.ha_delta:+d})"]
    if f.formal_charge_delta != 0:
        num_bits.append(f"the formal-charge change ({f.formal_charge_delta:+d})")
    num_bits.append(f"the {prop} values")
    lines = [
        f"- The answer is one complete molecule ({f.ha_target} heavy atoms), "
        f"not a fragment or partial structure.",
        f"- {_ucfirst(prop)} increases: {f.prop_value_source:g} -> "
        f"{f.prop_value_target:g} (delta {f.signed_delta:+g}).",
        f"- Property evidence uses {mode_word} reasoning, the correct regime "
        f"for {prop}.",
        f"- {_ucfirst(_join_plain(num_bits))} are recomputed from the source "
        f"and the answer, not assumed.",
        "- Whole-molecule redesign: the answer is a full molecule and no local "
        "before/after fragment edit is claimed.",
    ]
    return "Checks:\n" + "\n".join(lines)


def _join_clauses(clauses: list[str]) -> str:
    if len(clauses) == 1:
        return _ucfirst(clauses[0])
    return _ucfirst(", ".join(clauses[:-1]) + " and " + clauses[-1])


def _property_evidence(f: TdcPairFacts) -> str:
    mode = ADDITIVE_PROP[f.task]
    if mode == "oracle":
        return _property_evidence_oracle(f)
    if mode == "component":
        return _property_evidence_component(f)
    return _property_evidence_additive(f)


def render(f: TdcPairFacts) -> tuple[str, dict]:
    mode = ADDITIVE_PROP[f.task]
    prop_evidence = _property_evidence(f)

    think = "\n".join(
        [
            _objective(f),
            _source_facts(f),
            _target_facts(f),
            prop_evidence,
            _summary(f),
        ]
    )
    completion = f"<think>\n{think}\n</think>\n<answer>{f.target_canon}</answer>"

    meta = RowMeta(
        hop_class=f.hop_class,
        magnitude_class=f.magnitude_class,
        oracle_name=f.oracle_name,
        oracle_version=f.oracle_version,
        gained_groups=f.gained_groups,
        lost_groups=f.lost_groups,
        ha_delta=f.ha_delta,
        formal_charge_delta=f.formal_charge_delta,
        charge_change_mode=f.charge_change_mode,
        charge_basicity_class=f.charge_basicity_class,
        protonated_at_phys_pH=f.protonated_at_phys_pH,
        charge_change_sign=f.charge_change_sign,
        charge_acidity_class=f.charge_acidity_class,
        deprotonated_at_phys_pH=f.deprotonated_at_phys_pH,
        murcko_changed=f.murcko_changed,
        pharmacophore_status=f.pharmacophore_status,
        qed_desirability_improved=tuple(
            c for c, v in (f.qed_components or {}).items() if v.get("d_improved")
        ),
        ecfp_sim_to_nearest_train_target=f.ecfp_sim_to_nearest_train_target,
        prop_value_source=f.prop_value_source,
        prop_value_target=f.prop_value_target,
        signed_delta=f.signed_delta,
        target_smiles_canon=f.target_canon,
        property_evidence_mode=mode,
    )
    return completion, meta.__dict__


def render_sftb(f: TdcPairFacts) -> tuple[str, dict]:
    completion, meta = render(f)
    checks = _checks(f)
    summary = _summary(f)
    marker = f"\n{summary}\n</think>"
    assert marker in completion, "render_sftb: Summary marker not found"
    completion = completion.replace(marker, f"\n{checks}\n{summary}\n</think>", 1)
    return completion, meta


_STRUCT_MODE_HUMAN = {
    "single_region": "scaffold decoration",
    "scaffold_decoration": "scaffold decoration",
    "scaffold_hop": "scaffold hop",
}


def _structural_motif_signal(f: TdcPairFacts) -> str:
    if f.task == "drd2":
        if f.pharmacophore_names:
            return " / ".join(f.pharmacophore_names) + " D2 pharmacophore"
        if f.pharmacophore_status == "lost" and f.pharmacophore_names_source:
            return (
                "lost " + " / ".join(f.pharmacophore_names_source) + " D2 pharmacophore"
            )
        return "active chemotype"
    if not f.gained_groups:
        return "no dominant gained group"
    max_count = max(f.gained_groups.values())
    top = [g for g, c in f.gained_groups.items() if c == max_count]
    if len(top) > 1:
        return "mixed gained groups"
    return _human(top[0])


def _structural_evidence_explanatory(f: TdcPairFacts) -> str:
    bits = [
        f"MCS retains {f.mcs_num_atoms}/{f.ha_source} source heavy atoms "
        f"(frac {f.mcs_frac_source:g})",
        f"structural_mode: {f.hop_class} ({_STRUCT_MODE_HUMAN.get(f.hop_class, f.hop_class)})",
        f"structural_motif_signal: {_structural_motif_signal(f)}",
        f"net heavy-atom change {f.ha_delta:+d}",
    ]
    if f.formal_charge_delta != 0:
        bits.append(f"net formal-charge change {f.formal_charge_delta:+d}")
    if f.lost_groups:
        bits.append(f"removed {_grp_phrase(f.lost_groups)}")
    if f.gained_groups:
        bits.append(f"added {_grp_phrase(f.gained_groups)}")
    return "Structural evidence: " + "; ".join(bits) + "."


def _objective_explanatory(f: TdcPairFacts) -> str:
    return (
        f"Objective: increase {TASK_PROP_NAME[f.task]} "
        "(single-property TDC objective; no side or monitored property buckets)."
    )


def _property_mode_explanatory(f: TdcPairFacts) -> str:
    return f"{ADDITIVE_PROP[f.task]}_{f.magnitude_class}"


def _mode_decision_explanatory(f: TdcPairFacts) -> str:
    mode = ADDITIVE_PROP[f.task]
    prop_mode = _property_mode_explanatory(f)
    return (
        "Mode decision: Rule: property_mode = property_evidence_regime + "
        "magnitude_class. Here: "
        f"property_evidence_regime: {mode}; magnitude_class: {f.magnitude_class}; "
        f"property_mode: {prop_mode}."
    )


def _summary_explanatory(f: TdcPairFacts) -> str:
    motif = _structural_motif_signal(f)
    return (
        f"Summary: structural motif signal = {motif}; "
        f"net redesign gives a {f.magnitude_class} increase in "
        f"{TASK_PROP_NAME[f.task]} ({f.prop_value_source:g} -> "
        f"{f.prop_value_target:g})."
    )


def render_explanatory_v2(f: TdcPairFacts) -> tuple[str, dict]:
    mode = ADDITIVE_PROP[f.task]
    prop_evidence = _property_evidence(f)
    think = "\n\n".join(
        [
            _objective_explanatory(f),
            _structural_evidence_explanatory(f),
            prop_evidence,
            _mode_decision_explanatory(f),
            _summary_explanatory(f),
        ]
    )
    completion = f"<think>\n{think}\n</think>\n<answer>{f.target_canon}</answer>"

    _, base_meta = render(f)
    meta = dict(base_meta)
    meta["property_mode"] = _property_mode_explanatory(f)
    meta["structural_motif_signal"] = _structural_motif_signal(f)
    meta["structural_mode"] = f.hop_class
    meta["trace_schema"] = "objective_structural_property_mode_summary"
    meta["property_evidence_regime"] = mode
    return completion, meta


_DC_ANCHOR_HI = 0.70
_DC_ANCHOR_LO = 0.45

_DC_RISK_GENERIC = (
    "keep the retained source anchor when possible; avoid unrelated extra "
    "changes, disconnected fragments, and valence-heavy decorations."
)
_DC_RISK_SPECIFIC = {
    "logp": (
        "For logP, do not add unnecessary bulky fragments once the "
        "charge/polarity and lipophilicity changes are accounted for."
    ),
    "qed": (
        "For QED, avoid overshooting molecular weight, polarity, or "
        "lipophilicity because larger changes can lower the composite score."
    ),
    "drd2": (
        "For DRD2, keep the pharmacophore-compatible pattern without "
        "treating any single added group as sufficient."
    ),
}


def _dc_anchor_sentence(f: TdcPairFacts) -> str:
    frac = f.mcs_frac_source
    if frac >= _DC_ANCHOR_HI:
        return (
            "Use this retained chemistry as the main anchor and apply only "
            "the listed source-to-target differences."
        )
    if frac >= _DC_ANCHOR_LO:
        return (
            "Use the retained chemistry as the anchor where possible; the "
            "target changes several peripheral or scaffold-adjacent groups."
        )
    return (
        "The retained anchor is small in this pair; use the listed "
        "source-to-target differences as the boundary and do not add "
        "incidental changes."
    )


def _dc_objective(f: TdcPairFacts) -> str:
    return (
        f"Objective: increase {TASK_PROP_NAME[f.task]} while keeping the "
        "molecule close to the input when possible."
    )


def _dc_source_anchor(f: TdcPairFacts) -> str:
    return (
        f"Source anchor: MCS retains {f.mcs_num_atoms}/{f.ha_source} source heavy "
        f"atoms (frac {f.mcs_frac_source:g}). {_dc_anchor_sentence(f)}"
    )


def _dc_observed_changes(f: TdcPairFacts) -> str:
    diff_parts = []
    if f.lost_groups:
        diff_parts.append(f"remove {_grp_phrase(f.lost_groups)}")
    if f.gained_groups:
        diff_parts.append(f"add {_grp_phrase(f.gained_groups)}")
    if diff_parts:
        diff = "source-to-target differences " + _join_plain(diff_parts)
    else:
        diff = (
            "source-to-target differences leave the counted functional groups unchanged"
        )
    bits = [
        diff,
        f"net heavy-atom change {f.ha_delta:+d}",
        f"net formal-charge change {f.formal_charge_delta:+d}",
        f"structural_motif_signal = {_structural_motif_signal(f)}",
    ]
    return (
        "Observed changes: "
        + "; ".join(bits)
        + ". Avoid extra changes beyond the listed source-to-target differences."
    )


def _dc_property_signal_additive(f: TdcPairFacts) -> str:
    table = GROUP_DIRECTION_TABLE[f.task]
    sup_removals = {g: c for g, c in f.lost_groups.items() if table.get(g, 0) == -1}
    sup_additions = {g: c for g, c in f.gained_groups.items() if table.get(g, 0) == +1}
    opp_additions = {g: c for g, c in f.gained_groups.items() if table.get(g, 0) == -1}
    opp_removals = {g: c for g, c in f.lost_groups.items() if table.get(g, 0) == +1}

    clauses = []
    if sup_removals:
        clauses.append(f"removing {_grp_phrase(sup_removals)}")
    if sup_additions:
        clauses.append(f"adding {_grp_phrase(sup_additions)}")
    sign = _charge_sign_word(f)
    if f.charge_change_mode in ("removal", "mixed"):
        clauses.append(f"removing the {sign} fragment ({_phys_protonation_note(f)})")
    elif f.charge_change_mode == "deprotonation":
        clauses.append(f"neutralizing the {sign} center ({_phys_protonation_note(f)})")

    prop = TASK_PROP_NAME[f.task]
    if clauses:
        body = (
            f"{_join_clauses(clauses)} lowers polar/ionic burden and adds "
            f"lipophilic surface, which is consistent with higher {prop}"
        )
    else:
        body = f"the listed changes are consistent with higher {prop}"

    opp = []
    if opp_additions:
        opp.append(f"adding {_grp_phrase(opp_additions)}")
    if opp_removals:
        opp.append(f"removing {_grp_phrase(opp_removals)}")
    if opp:
        body += (
            f"; opposing changes ({_join_plain(opp)}) raise polarity but are "
            f"outweighed by the listed changes"
        )

    dg = len(f.gained_groups) + len(f.lost_groups)
    if abs(f.ha_delta) >= _N3_HA_THRESHOLD and dg <= _N3_DISTINCT_GROUPS_MAX:
        body += (
            "; the listed groups only partially account for the change "
            f"(Δheavy {f.ha_delta:+d}), so functional-group accounting is partial"
        )
    elif (
        f.signed_delta >= _N3B_DELTA_THRESHOLD
        and dg <= _N3_DISTINCT_GROUPS_MAX
        and f.formal_charge_delta == 0
    ):
        body += (
            "; the calculated gain is large relative to the listed group "
            "changes, so functional-group accounting is partial"
        )

    return (
        f"Property signal: {body}. Calculated {prop} {f.prop_value_source:g} -> "
        f"{f.prop_value_target:g} (delta {f.signed_delta:+g}) confirms the "
        "observed direction."
    )


def _dc_property_signal_component(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    comps = f.qed_components or {}
    improved = [c for c in comps if comps[c].get("d_improved")]
    parts = [
        f"{_QED_COMP_HUMAN[c]} desirability "
        f"(raw {comps[c]['source']:g} -> {comps[c]['target']:g})"
        for c in improved
    ]
    if parts:
        body = "the improved component desirability is " + ", ".join(parts)
    else:
        body = "the change rebalances size, lipophilicity and alert load"

    dropped = [
        c
        for c in comps
        if not comps[c].get("d_improved")
        and (comps[c].get("d_source", 0.0) - comps[c].get("d_target", 0.0))
        > _N5_DI_DROP_THRESHOLD
    ]
    if dropped:
        names = _join_plain([f"{_QED_COMP_HUMAN[c]} desirability" for c in dropped])
        body += f", at some cost to {names}, which falls as a tradeoff"

    return (
        f"Property signal: {prop} is composite; {body}. Calculated {prop} "
        f"{f.prop_value_source:g} -> {f.prop_value_target:g} "
        f"(delta {f.signed_delta:+g}) confirms the observed direction."
    )


def _dc_property_signal_oracle(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    names = " / ".join(f.pharmacophore_names)
    st = f.pharmacophore_status
    if st == "retained" and f.pharmacophore_names:
        clause = f"the target retains the {names} D2 pharmacophore"
    elif st == "formed" and f.pharmacophore_names:
        clause = f"the target introduces the {names} D2 pharmacophore"
    elif st == "lost" and f.pharmacophore_names_source:
        src = " / ".join(f.pharmacophore_names_source)
        clause = (
            f"the source {src} D2 pharmacophore is not retained, yet the "
            "classifier scores the target higher"
        )
    else:
        clause = (
            "the target presents an active chemotype with no single named "
            "D2 pharmacophore"
        )
    return (
        f"Property signal: {prop} is a whole-molecule pharmacophore property; "
        f"{clause}. DRD2 classifier score {f.prop_value_source:g} -> "
        f"{f.prop_value_target:g} (delta {f.signed_delta:+g}) confirms the "
        "observed direction."
    )


def _dc_property_signal(f: TdcPairFacts) -> str:
    mode = ADDITIVE_PROP[f.task]
    if mode == "oracle":
        return _dc_property_signal_oracle(f)
    if mode == "component":
        return _dc_property_signal_component(f)
    return _dc_property_signal_additive(f)


def _dc_risk_control(f: TdcPairFacts) -> str:
    return f"Risk control: {_DC_RISK_GENERIC} {_DC_RISK_SPECIFIC[f.task]}"


def _dc_summary(f: TdcPairFacts) -> str:
    prop = TASK_PROP_NAME[f.task]
    return (
        "Summary: the listed source-to-target changes are consistent with the "
        f"observed {prop} shift ({f.prop_value_source:g} -> "
        f"{f.prop_value_target:g}); apply those changes and stop."
    )


def render_design_control_v1(f: TdcPairFacts) -> tuple[str, dict]:
    mode = ADDITIVE_PROP[f.task]
    think = "\n\n".join(
        [
            _dc_objective(f),
            _dc_source_anchor(f),
            _dc_observed_changes(f),
            _dc_property_signal(f),
            _dc_risk_control(f),
            _dc_summary(f),
        ]
    )
    completion = f"<think>\n{think}\n</think>\n<answer>{f.target_canon}</answer>"

    _, base_meta = render(f)
    meta = dict(base_meta)
    meta["structural_motif_signal"] = _structural_motif_signal(f)
    meta["mcs_frac_source"] = f.mcs_frac_source
    meta["anchor_band"] = (
        "hi"
        if f.mcs_frac_source >= _DC_ANCHOR_HI
        else "mid"
        if f.mcs_frac_source >= _DC_ANCHOR_LO
        else "lo"
    )
    meta["trace_schema"] = "objective_anchor_observed_property_risk_summary"
    meta["property_evidence_regime"] = mode
    meta["property_mode"] = f"{mode}_{f.magnitude_class}"
    return completion, meta
