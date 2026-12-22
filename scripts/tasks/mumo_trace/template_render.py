from __future__ import annotations

import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TASKS = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_TASKS) not in sys.path:
    sys.path.insert(0, str(_TASKS))

from site_motif_trace.analyzer import display_group
from spec import (
    MumoMoleculeDiff,
    PROPERTY_LONGNAME_MAP,
    TRAIN_EVAL_AUDIT_PROPS,
    MONITORED_ONLY_PROPS,
)


_SHORT_TO_LONG: dict[str, str] = {v: k for k, v in PROPERTY_LONGNAME_MAP.items()}


def _humanize_requested(requested: tuple[str, ...]) -> str:
    glosses = []
    for p in requested:
        long = _SHORT_TO_LONG.get(p, p)
        long_clean = re.sub(r"\s*\([^()]*\)\s*$", "", long).strip()
        glosses.append(long_clean if long_clean != p else p)
    short_list = ", ".join(requested)
    gloss_list = ", ".join(glosses)
    if gloss_list == short_list:
        return short_list
    return f"{short_list} (i.e. {gloss_list})"


def _a_or_an(word: str) -> str:
    if not word:
        return "a"
    return "an" if word[0].lower() in "aeiou" else "a"


def _motif_phrase(motif: str | None) -> str:
    if motif is None:
        return "no clear motif"
    if motif == "composite_edit":
        return "a composite edit"
    label = display_group(motif)
    return f"{_a_or_an(label)} {label} edit"


def _motif_dominance_phrase(diff: "MumoMoleculeDiff") -> str:
    motif = diff.base.target_motif
    if motif is None:
        return "with no clear motif"
    if motif == "composite_edit":
        return "via a composite edit"
    label = display_group(motif)
    if diff.structural_mode == "composite":
        return f"with {label} as the dominant motif signal"
    return f"via {_a_or_an(label)} {label} edit"


def _step1(diff: MumoMoleculeDiff) -> str:
    requested = ", ".join(diff.parsed_directive.requested_props)
    side = diff.property_buckets.train_audit_side_props
    side_str = ", ".join(side) if side else "(none)"
    mon = ", ".join(MONITORED_ONLY_PROPS)
    return (
        f"Objective: increase {requested} (inference-checked). Side "
        f"{side_str} (train-audit only). Mon: {mon} (never evaluator). "
        f"Side+mon are not objectives."
    )


def _step2(diff: MumoMoleculeDiff) -> str:
    motif = diff.base.target_motif
    if motif == "composite_edit":
        motif_clause = (
            "dominant_motif: composite_edit (no single motif explains "
            "the shift); proxy_supports_all: False"
        )
    else:
        label = display_group(motif) if motif else "no clear motif"
        support = (
            "jointly support" if diff.proxy_supports_all else "do not jointly support"
        )
        motif_clause = (
            f"dominant_motif: {label}; structural proxy signals "
            f"{support} req 3 → proxy_supports_all: "
            f"{diff.proxy_supports_all}"
        )
    return (
        f"Structural evidence: MCS leaves {diff.disjoint_components} "
        f"disjoint → structural_mode: {diff.structural_mode}. "
        f"{motif_clause}."
    )


def _step3(diff: MumoMoleculeDiff) -> str:
    requested = diff.parsed_directive.requested_props
    side = diff.property_buckets.train_audit_side_props
    mc = diff.property_buckets.metadata_changes

    def _fmt(props):
        return " | ".join(f"{p} {mc[p]:+.2f}" for p in props)

    req_signs = all(mc[p] > 0 for p in requested)
    side_neg = [p for p in side if mc[p] < 0]
    side_zero = [p for p in side if mc[p] == 0]
    side_pos = [p for p in side if mc[p] > 0]
    if side_neg:
        side_phrase = "regress: " + ", ".join(f"{p}: {mc[p]:+.2f}" for p in side_neg)
        if side_pos:
            side_phrase += "; positive: " + ", ".join(side_pos)
        if side_zero:
            side_phrase += "; unchanged: " + ", ".join(side_zero)
    elif side_zero:
        side_phrase = "unchanged: " + ", ".join(side_zero)
        if side_pos:
            side_phrase += "; positive: " + ", ".join(side_pos)
    else:
        side_phrase = "all positive"
    mut_delta = mc[MONITORED_ONLY_PROPS[0]]
    req_phrase = (
        "all positive"
        if req_signs
        else "MIXED (should not happen — directive parser enforces all-increase)"
    )
    if side_neg:
        side_sum = "regress: " + ", ".join(f"{p}{mc[p]:+.2f}" for p in side_neg)
    elif side_zero:
        side_sum = f"unchanged: {', '.join(side_zero)}"
    else:
        side_sum = "all ↑"
    lines = [
        "Property evidence: target-metadata deltas:",
        f"  Req (inference): {_fmt(requested)}",
        f"  Side (train-audit only): {_fmt(side)}",
        f"  Mon (never evaluator): {_fmt(MONITORED_ONLY_PROPS)}",
        f"Req: all ↑. Side: {side_sum}. Mon: {mut_delta:+.2f}.",
    ]
    return "\n".join(lines)


def _step4(diff: MumoMoleculeDiff) -> str:
    mc = diff.property_buckets.metadata_changes
    side = diff.property_buckets.train_audit_side_props
    side_neg = [p for p in side if mc[p] < 0]
    side_zero = [p for p in side if mc[p] == 0]
    all_audit_up = all(mc[p] > 0 for p in TRAIN_EVAL_AUDIT_PROPS)

    rule = (
        "Rule: synergy = all5>0 AND single_region AND proxy=True; "
        "regressive = any side<0; else balanced."
    )
    if diff.property_mode == "synergy":
        observation = "all5>0, single_region, proxy=True — gate cleared"
    elif diff.property_mode == "regressive_tradeoff":
        side_neg_str = ", ".join(f"{p}: {mc[p]:+.2f}" for p in side_neg)
        observation = f"any-side<0 fires ({side_neg_str})"
    else:
        if all_audit_up and not side_zero:
            fail_bits = []
            if diff.structural_mode != "single_region":
                fail_bits.append(f"structural_mode: {diff.structural_mode}")
            if not diff.proxy_supports_all:
                fail_bits.append(f"proxy_supports_all: {diff.proxy_supports_all}")
            why = " and ".join(fail_bits) or "synergy gate not cleared"
            observation = f"all 5 train-audit > 0, but synergy gate fails ({why})"
        else:
            sz = ", ".join(side_zero) if side_zero else "(none)"
            observation = f"side {sz} unchanged, no side<0 — side-neutral"
    return (
        f"Mode decision: {rule} Here: {observation}. property_mode: "
        f"{diff.property_mode}."
    )


def _summary_synergy(diff: MumoMoleculeDiff, req_delta_str: str, motif_phr: str) -> str:
    motif = diff.base.target_motif
    motif_bare = display_group(motif) if motif else "structural"
    return (
        f"Summary: req 3 ↑ via a {motif_bare} edit; synergy "
        f"(all 5 train-audit ↑, single_region, proxy=True); only req 3 "
        f"are inference-checked."
    )


def _summary_balanced(
    diff: MumoMoleculeDiff, req_delta_str: str, motif_phr: str
) -> str:
    metadata = diff.property_buckets.metadata_changes
    side = diff.property_buckets.train_audit_side_props
    all_audit_up = all(metadata[p] > 0 for p in TRAIN_EVAL_AUDIT_PROPS)
    side_zero = [p for p in side if metadata[p] == 0]
    dom = _motif_dominance_phrase(diff)
    if all_audit_up and not side_zero:
        why_bits = []
        if diff.structural_mode == "composite":
            why_bits.append("composite")
        if not diff.proxy_supports_all:
            why_bits.append("proxy=False")
        why = " + ".join(why_bits) or "gate fail"
        return (
            f"Summary: req 3 ↑ {dom}; balanced_tradeoff (all5>0 but "
            f"{why} — synergy not claimed)."
        )
    side_zero_str = ", ".join(side_zero) if side_zero else "(none)"
    return (
        f"Summary: req 3 ↑ {dom}; balanced_tradeoff (side "
        f"{side_zero_str} unchanged, not inference)."
    )


def _summary_regressive(
    diff: MumoMoleculeDiff, req_delta_str: str, motif_phr: str
) -> str:
    metadata = diff.property_buckets.metadata_changes
    side = diff.property_buckets.train_audit_side_props
    side_neg = [p for p in side if metadata[p] < 0]
    side_neg_str = ", ".join(f"{p}: {metadata[p]:+.2f}" for p in side_neg)
    dom = _motif_dominance_phrase(diff)
    return (
        f"Summary: req 3 ↑ {dom}; regressive_tradeoff (side regress: "
        f"{side_neg_str}; not inference)."
    )


def _summary(diff: MumoMoleculeDiff) -> str:
    requested = diff.parsed_directive.requested_props
    metadata = diff.property_buckets.metadata_changes
    req_delta_str = ", ".join(f"{p}: {metadata[p]:+.3f}" for p in requested)
    motif_phr = _motif_phrase(diff.base.target_motif)
    if diff.property_mode == "synergy":
        return _summary_synergy(diff, req_delta_str, motif_phr)
    if diff.property_mode == "balanced_tradeoff":
        return _summary_balanced(diff, req_delta_str, motif_phr)
    if diff.property_mode == "regressive_tradeoff":
        return _summary_regressive(diff, req_delta_str, motif_phr)
    return f"Summary: unknown property_mode {diff.property_mode!r}."


def render_explanatory(diff: MumoMoleculeDiff) -> str:
    step1 = _step1(diff)
    step2 = _step2(diff)
    step3 = _step3(diff)
    step4 = _step4(diff)
    summary = _summary(diff)
    think = f"<think>\n{step1}\n\n{step2}\n\n{step3}\n\n{step4}\n\n{summary}\n</think>"
    answer = f"<answer>{diff.base.target_smiles}</answer>"
    return f"{think}\n{answer}"


def render_site_motif(diff: MumoMoleculeDiff) -> str:
    raise NotImplementedError(
        "MUMO-B site/motif procedural template deferred to development "
        "order step 6; implement after MUMO-A audit clears full 1500/task."
    )


_FORBIDDEN_EVALUATOR_CLAIM_PATTERNS = [
    r"all\s+evaluator\s+props?\s+(?:improve|increase|are\s+up|↑)",
    r"all\s+evaluator[- ]scored\s+propert(?:y|ies)\s+(?:improve|increase|↑)",
    r"satisfies\s+(?:the\s+)?evaluator(?:'s)?\s+5[- ]prop\s+criterion",
    r"all\s+5\s+evaluator\s+(?:props|properties)\s+(?:improve|increase|↑)",
    r"meets\s+(?:the\s+)?evaluator(?:'s)?\s+full\s+criterion",
    r"all\s+5\s+train[- ]audit\s*↑",
    r"all\s+5\s+train[- ]audit\s+(?:props?|properties?)\s+(?:↑|increase|improve)",
]
_FORBIDDEN_EVAL_RE = [
    re.compile(p, re.IGNORECASE) for p in _FORBIDDEN_EVALUATOR_CLAIM_PATTERNS
]

_SIDE_LINE_RE = re.compile(r"Side \(train-audit only\):[^\n]*")
_MON_LINE_RE = re.compile(r"Mon \(never evaluator\):[^\n]*")
_REQ_LINE_RE = re.compile(r"Req \(inference\):[^\n]*")


def audit_rendered_trace(text: str, diff: MumoMoleculeDiff) -> list[str]:
    flags: list[str] = []
    metadata = diff.property_buckets.metadata_changes
    all_audit_up = all(metadata[p] > 0 for p in TRAIN_EVAL_AUDIT_PROPS)

    if not all_audit_up:
        for pat in _FORBIDDEN_EVAL_RE:
            m = pat.search(text)
            if m:
                flags.append(f"forbidden_evaluator_claim: matched {m.group(0)!r}")

    if diff.property_mode == "balanced_tradeoff":
        if f"structural_mode: {diff.structural_mode}" not in text:
            flags.append("balanced_missing_structural_mode_verbatim")
        if f"proxy_supports_all: {diff.proxy_supports_all}" not in text:
            flags.append("balanced_missing_proxy_supports_all_verbatim")

    if diff.property_mode == "regressive_tradeoff":
        side_neg = [
            p for p in diff.property_buckets.train_audit_side_props if metadata[p] < 0
        ]
        if not side_neg:
            flags.append("regressive_no_side_neg_in_metadata")
        for p in side_neg:
            if not re.search(rf"\b{re.escape(p)}\b", text):
                flags.append(f"regressive_missing_side_prop:{p}")

    if diff.base.target_motif == "composite_edit":
        low = text.lower()
        if ("no single motif" not in low) and ("composite edit" not in low):
            flags.append("composite_missing_disclaimer")

    for p in ("hia", "mutagenicity"):
        if re.search(rf"increase\s+{p}\b", text, re.IGNORECASE):
            flags.append(f"hia_mut_framed_as_goal:{p}")

    req_line = _REQ_LINE_RE.search(text)
    side_line = _SIDE_LINE_RE.search(text)
    mon_line = _MON_LINE_RE.search(text)
    if side_line is None:
        flags.append("missing_side_line")
    if mon_line is None:
        flags.append("missing_mon_line")
    if "hia" not in diff.parsed_directive.requested_props:
        if side_line is None or "hia" not in side_line.group(0):
            flags.append("hia_not_in_side_line")
        if req_line and re.search(r"\bhia\b", req_line.group(0)):
            flags.append("hia_on_req_line")
    if mon_line is None or "mutagenicity" not in mon_line.group(0):
        flags.append("mut_not_in_mon_line")
    if req_line and re.search(r"\bmutagenicity\b", req_line.group(0)):
        flags.append("mut_on_req_line")

    return flags
