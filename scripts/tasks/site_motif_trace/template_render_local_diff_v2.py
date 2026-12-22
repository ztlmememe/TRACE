from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from rdkit import Chem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyzer import (
    MoleculeDiff,
    display_group,
    proxy_supports_direction,
)
from local_diff import LocalDiffResult


def canonical(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    return Chem.MolToSmiles(mol, canonical=True)


def _claim_map(row: dict[str, Any]) -> dict[str, Any]:
    out = {
        "source_group": None,
        "target_group": None,
        "property": None,
        "direction": None,
    }
    for c in row.get("target_claim", []):
        if c.get("kind") == "group_count":
            if c.get("delta", 0) > 0:
                out["target_group"] = c["group"]
            elif c.get("delta", 0) < 0:
                out["source_group"] = c["group"]
        elif c.get("kind") == "property":
            out["property"] = c["property"]
            out["direction"] = c["direction"]
    return out


def _objective(row: dict[str, Any]) -> str:
    task = row["task"]
    c = _claim_map(row)
    if task == "add_component":
        return (
            f"Add one {display_group(c['target_group'])} to the full parent molecule."
        )
    if task == "del_component":
        return f"Remove one {display_group(c['source_group'])} from the full parent molecule."
    if task == "sub_component":
        return (
            f"Replace one {display_group(c['source_group'])} with "
            f"{display_group(c['target_group'])} on the full parent molecule."
        )
    return f"{c['direction']} {c['property']} over the full parent molecule."


def _strategy(row: dict[str, Any], diff: MoleculeDiff) -> str:
    task = row["task"]
    c = _claim_map(row)
    if task == "add_component":
        return f"Install the requested {display_group(c['target_group'])} while preserving the parent scaffold."
    if task == "del_component":
        return f"Remove only the selected {display_group(c['source_group'])} and keep the remaining scaffold connected."
    if task == "sub_component":
        return (
            f"Swap the local motif at one anchor without deleting unrelated scaffold."
        )
    prop = (c["property"] or task).lower()
    direction = c["direction"] or "adjust"
    g = diff.target_motif or "local motif"
    g_disp = display_group(g)
    if diff.target_motif == "composite_edit":
        return f"Use a localized composite edit to move {prop.upper()} {direction} while retaining scaffold identity."
    if prop == "logp":
        return "Tune hydrophobic/polar balance with the smallest localized scaffold-preserving edit."
    if prop == "mr":
        return "Tune size or polarizability with a localized scaffold-preserving edit."
    if prop == "qed":
        return "Rebalance size, polarity, and ring burden with a localized scaffold-preserving edit."
    return f"Apply a local {g_disp} edit to move {prop.upper()} {direction}."


def _chemical_intent(row: dict[str, Any], diff: MoleculeDiff) -> str:
    task = row["task"]
    c = _claim_map(row)
    if task == "add_component":
        return f"The added {display_group(c['target_group'])} supplies the requested motif while the answer remains the full molecule."
    if task == "del_component":
        return f"Removing the selected {display_group(c['source_group'])} subtracts that motif without treating the product as a fragment."
    if task == "sub_component":
        return (
            f"The substitution changes {display_group(c['source_group'])} to "
            f"{display_group(c['target_group'])} at one local site while preserving scaffold context."
        )
    prop = c["property"] or task.upper()
    direction = c["direction"] or "requested direction"
    support = (
        "supports"
        if proxy_supports_direction(diff, prop, direction)
        else "is verified by"
    )
    return f"The local structural diff {support} the requested {prop} {direction} on the complete molecule."


def _task_check(row: dict[str, Any], diff: MoleculeDiff) -> str:
    task = row["task"]
    c = _claim_map(row)
    if task == "add_component":
        return f"{display_group(c['target_group'])} count increases by 1; heavy-atom change {diff.heavy_atom_delta:+d}"
    if task == "del_component":
        return f"{display_group(c['source_group'])} count decreases by 1; heavy-atom change {diff.heavy_atom_delta:+d}"
    if task == "sub_component":
        return (
            f"{display_group(c['source_group'])} decreases by 1 and "
            f"{display_group(c['target_group'])} increases by 1"
        )
    return f"{c['property']} moves in the requested direction ({c['direction']})"


def _render_local_edits(local: LocalDiffResult) -> str:
    blocks: list[str] = []
    for i, edit in enumerate(local.local_edits, start=1):
        blocks.append(
            f"{i}. Site: {edit.site}\n"
            f"   Before: {edit.before}\n"
            f"   After:  {edit.after}\n"
            f"   Check: {edit.check}"
        )
    return "\n\n".join(blocks)


def render(
    row: dict[str, Any], diff: MoleculeDiff, local: LocalDiffResult
) -> tuple[str, dict[str, Any]]:
    preserve = local.preserve_motifs[:4]
    keep_text = ", ".join(preserve) if preserve else "parent scaffold core"
    think = (
        "<think>\n"
        f"Objective: {_objective(row)}\n\n"
        f"Strategy: {_strategy(row, diff)}\n\n"
        "Local edits:\n"
        f"{_render_local_edits(local)}\n\n"
        f"Chemical intent: {_chemical_intent(row, diff)}\n\n"
        "Preserve:\n"
        "- Output the complete edited molecule, not a detached group or local fragment.\n"
        f"- Keep {keep_text} unchanged.\n\n"
        "Checks:\n"
        "- valid full-molecule SMILES\n"
        "- all local edits applied\n"
        "- parent scaffold retained\n"
        "- no unrelated scaffold deletion\n"
        f"- {_task_check(row, diff)}\n"
        "</think>"
    )
    completion = f"{think}\n<answer>{canonical(row['target_smiles'])}</answer>"
    audit = local.to_metadata()
    audit["target_motif"] = diff.target_motif
    return completion, audit
