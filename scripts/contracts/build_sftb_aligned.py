import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "tasks", "site_motif_trace"))

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from analyzer import display_group, chemically_filtered_count
from local_diff import NOT_EXTRACTABLE

_CHECKABLE_PRESERVE = (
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
)

_PROP_PRETTY = {
    "bbbp": "BBB permeability",
    "drd2": "DRD2 inhibition",
    "qed": "QED (drug-likeness)",
    "plogp": "penalized logP",
    "hia": "HIA",
    "mutagenicity": "mutagenicity",
}
_HALO_ELEMS = {"F", "Cl", "Br", "I"}


def _canon(smi):
    m = Chem.MolFromSmiles(smi or "")
    return Chem.MolToSmiles(m, canonical=True) if m else (smi or "")


def _frag_heavy(frag):
    if not frag or frag == NOT_EXTRACTABLE:
        return 0
    m = Chem.MolFromSmiles(frag) or Chem.MolFromSmarts(frag)
    try:
        return m.GetNumHeavyAtoms() if m is not None else 0
    except Exception:
        return 0


def _directions(instruction, props):
    txt = (instruction or "").lower()
    out = {}
    for p in props:
        out[p] = "decrease" if (f"decrease {p}" in txt) else "increase"
    return out


def _group_items(diff):
    gd = {g: d for g, d in (diff.group_delta or {}).items() if d != 0}
    indiv = any(g in _HALO_ELEMS for g in gd)
    items = []
    for g, d in gd.items():
        if g == "halo" and indiv:
            continue
        items.append((display_group(g), d))
    return items


def _net_phrase(diff):
    parts = [f"{name} {d:+d}" for name, d in _group_items(diff)]
    return "; ".join(parts + [f"heavy atoms {diff.heavy_atom_delta:+d}"])


def _check_group_lines(diff):
    out = []
    for name, d in _group_items(diff):
        if abs(d) == 1:
            out.append(f"{name} count {'increases' if d > 0 else 'decreases'} by 1")
    return out


def _local_change_phrase(edit):
    d = _frag_heavy(edit.after) - _frag_heavy(edit.before)
    if d > 0:
        return f"at {edit.site}: a substituent is introduced (+{d} heavy atoms)"
    if d < 0:
        return f"at {edit.site}: a substituent is removed ({d} heavy atoms)"
    return f"at {edit.site}: the local substituent is modified (size unchanged)"


def render(row, diff, local):
    props = row["task"].split("+")
    dirs = _directions(row.get("instruction", ""), props)
    pretty = ", ".join(f"{dirs[p]} {_PROP_PRETTY.get(p, p)}" for p in props)
    prop_list = ", ".join(props)
    structural_mode = row.get("structural_mode", "single_region")

    edits = list(local.local_edits)
    ext = [
        e for e in edits if e.before != NOT_EXTRACTABLE and e.after != NOT_EXTRACTABLE
    ]
    n_tot, n_ext = len(edits), len(ext)
    if n_ext >= 1 and n_ext == n_tot:
        bucket = "extractable"
    elif n_ext >= 1:
        bucket = "partial_extractable"
    else:
        bucket = "fully_diffuse"

    net = _net_phrase(diff)
    if bucket == "extractable":
        lines = [f"- {_local_change_phrase(e)}" for e in ext]
        local_block = "\n".join(lines) + f"\n- net structural change: {net}"
    elif bucket == "partial_extractable":
        lines = [f"- {_local_change_phrase(e)}" for e in ext]
        local_block = (
            "\n".join(lines)
            + f"\n- remaining change is not deterministically localizable; "
            f"net structural change: {net}"
        )
    else:
        local_block = (
            f"- diffuse rearrangement; no deterministic local fragment claim\n"
            f"- net structural change: {net}"
        )

    motif = row.get("target_motif") or "local motif"
    proxy = row.get("proxy_supports_all")
    struct_ev = (
        f"MCS leaves {row.get('disjoint_components', 1)} disjoint region(s); structural mode "
        f"{structural_mode}; dominant motif {motif}; structural proxies "
        f"{'jointly support' if proxy else 'do not jointly support'} all requested directions."
    )
    mc = row.get("metadata_changes", {}) or {}

    def _meta_dir(p):
        v = mc.get(p)
        if isinstance(v, (int, float)) and v != 0:
            return "increases" if v > 0 else "decreases"
        return f"{dirs[p]}s"

    prop_ev = (
        "; ".join(f"{_PROP_PRETTY.get(p, p)} {_meta_dir(p)}" for p in props)
        + " from source to target (per target metadata)"
    )

    dir_phrase = ", ".join(f"{p} {dirs[p]}" for p in props)

    src_mol = Chem.MolFromSmiles(row["source_smiles"])
    tgt_mol = Chem.MolFromSmiles(row["target_smiles"])
    keep_groups = []
    if src_mol is not None and tgt_mol is not None:
        for g in _CHECKABLE_PRESERVE:
            cs = chemically_filtered_count(src_mol, g)
            if cs > 0 and cs == chemically_filtered_count(tgt_mol, g):
                keep_groups.append(display_group(g))
            if len(keep_groups) >= 3:
                break
    keep_named = ", ".join(keep_groups)

    check_lines = [
        "- valid full-molecule SMILES",
        f"- requested property directions improve ({dir_phrase})",
    ]
    for c in _check_group_lines(diff):
        check_lines.append(f"- {c} (matches input->output)")
    if keep_groups:
        check_lines.append(f"- {keep_named} remain unchanged")

    think = (
        "<think>\n"
        f"Objective: {pretty} on the complete molecule.\n\n"
        f"Strategy: use localized or scaffold-level structural changes that jointly support "
        f"the requested property directions ({structural_mode}).\n\n"
        f"Structural evidence: {struct_ev}\n\n"
        f"Property evidence: {prop_ev}.\n\n"
        f"Local / net change:\n{local_block}\n\n"
        "Preserve:\n"
        "- Output the complete edited molecule, not a detached group or local fragment.\n"
        f"- Keep the parent scaffold core intact"
        f"{('; keep ' + keep_named + ' unchanged') if keep_groups else ''}.\n\n"
        "Checks:\n" + "\n".join(check_lines) + "\n"
        "</think>"
    )
    completion = f"{think}\n<answer>{_canon(row['target_smiles'])}</answer>"
    return completion, bucket
