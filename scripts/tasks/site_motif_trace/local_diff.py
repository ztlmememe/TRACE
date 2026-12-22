from __future__ import annotations

import sys
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyzer import (
    MoleculeDiff,
    aromatic_ring_count,
    chemically_filtered_count,
    display_group,
    mol_from_smiles,
    ring_count,
)


NOT_EXTRACTABLE = "not deterministically extractable"


@dataclass
class McsMapping:
    input_to_target: dict[int, int] = field(default_factory=dict)
    target_to_input: dict[int, int] = field(default_factory=dict)
    smarts: str = ""
    retained_bonds: int = 0
    changed_region_count: int = 0
    mapping_status: str = "failed"


@dataclass
class LocalEdit:
    site: str
    before: str
    after: str
    check: str
    status: str
    input_atoms: list[int] = field(default_factory=list)
    target_atoms: list[int] = field(default_factory=list)
    anchor_input_atoms: list[int] = field(default_factory=list)
    changed_bonds: list[str] = field(default_factory=list)


@dataclass
class LocalDiffResult:
    local_edits: list[LocalEdit]
    mapping: McsMapping
    fragment_extraction_status: str
    fragment_extraction_status_per_step: list[str]
    edit_complexity: str
    think_length_warning: bool
    preserve_motifs: list[str]
    deterministic_changed_regions: int
    anchor_description: str
    site_grounding_status: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "num_local_edit_steps": len(self.local_edits),
            "edit_complexity": self.edit_complexity,
            "think_length_warning": self.think_length_warning,
            "fragment_extraction_status": self.fragment_extraction_status,
            "fragment_extraction_status_per_step": self.fragment_extraction_status_per_step,
            "local_fragments_before": [e.before for e in self.local_edits],
            "local_fragments_after": [e.after for e in self.local_edits],
            "local_edits": [asdict(e) for e in self.local_edits],
            "preserve_motifs": self.preserve_motifs,
            "anchor_description": self.anchor_description,
            "site_grounding_status": self.site_grounding_status,
            "deterministic_changed_regions": self.deterministic_changed_regions,
            "mcs_mapping_status": self.mapping.mapping_status,
            "mcs_retained_bonds": self.mapping.retained_bonds,
        }


def _canonical_ranks(mol: Chem.Mol) -> list[int]:
    try:
        return list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    except Exception:
        return list(range(mol.GetNumAtoms()))


def _substruct_matches(
    mol: Chem.Mol, patt: Chem.Mol, cap: int = 64
) -> list[tuple[int, ...]]:
    try:
        return list(mol.GetSubstructMatches(patt, uniquify=False, maxMatches=cap))
    except TypeError:
        return list(mol.GetSubstructMatches(patt, uniquify=False))[:cap]


def _connected_components(mol: Chem.Mol, atoms: set[int]) -> list[set[int]]:
    atoms = set(atoms)
    comps: list[set[int]] = []
    while atoms:
        start = atoms.pop()
        comp = {start}
        q: deque[int] = deque([start])
        while q:
            a_idx = q.popleft()
            for nb in mol.GetAtomWithIdx(a_idx).GetNeighbors():
                j = nb.GetIdx()
                if j in atoms:
                    atoms.remove(j)
                    comp.add(j)
                    q.append(j)
        comps.append(comp)
    return comps


def _bond_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def _changed_bonds(
    in_mol: Chem.Mol, tgt_mol: Chem.Mol, i2t: dict[int, int], t2i: dict[int, int]
) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    for b in in_mol.GetBonds():
        ia, ib = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if ia not in i2t or ib not in i2t:
            continue
        ta, tb = i2t[ia], i2t[ib]
        tbond = tgt_mol.GetBondBetweenAtoms(ta, tb)
        key = _bond_key(ia, ib)
        seen.add(key)
        if tbond is None:
            out.append((ia, ib, "bond removed among retained atoms"))
        elif tbond.GetBondTypeAsDouble() != b.GetBondTypeAsDouble():
            out.append((ia, ib, "bond order changed among retained atoms"))
    for b in tgt_mol.GetBonds():
        ta, tb = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if ta not in t2i or tb not in t2i:
            continue
        ia, ib = t2i[ta], t2i[tb]
        key = _bond_key(ia, ib)
        if key in seen:
            continue
        out.append((ia, ib, "bond formed among retained atoms"))
    return out


def _retained_bond_count(
    in_mol: Chem.Mol, tgt_mol: Chem.Mol, i2t: dict[int, int]
) -> int:
    n = 0
    for b in in_mol.GetBonds():
        ia, ib = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if ia not in i2t or ib not in i2t:
            continue
        tb = tgt_mol.GetBondBetweenAtoms(i2t[ia], i2t[ib])
        if tb is not None and tb.GetBondTypeAsDouble() == b.GetBondTypeAsDouble():
            n += 1
    return n


def _region_keys_for_mapping(
    in_mol: Chem.Mol, tgt_mol: Chem.Mol, i2t: dict[int, int]
) -> set[tuple[int, ...]]:
    t2i = {v: k for k, v in i2t.items()}
    keys: set[tuple[int, ...]] = set()
    in_unmapped = set(range(in_mol.GetNumAtoms())) - set(i2t)
    tgt_unmapped = set(range(tgt_mol.GetNumAtoms())) - set(t2i)
    for comp in _connected_components(in_mol, in_unmapped):
        anchors = sorted(
            {
                nb.GetIdx()
                for a in comp
                for nb in in_mol.GetAtomWithIdx(a).GetNeighbors()
                if nb.GetIdx() in i2t
            }
        )
        keys.add(tuple(anchors) if anchors else tuple(sorted(comp)))
    for comp in _connected_components(tgt_mol, tgt_unmapped):
        anchors = sorted(
            {
                t2i[nb.GetIdx()]
                for a in comp
                for nb in tgt_mol.GetAtomWithIdx(a).GetNeighbors()
                if nb.GetIdx() in t2i
            }
        )
        keys.add(tuple(anchors) if anchors else tuple(sorted(t2i.values())))
    for ia, ib, _ in _changed_bonds(in_mol, tgt_mol, i2t, t2i):
        keys.add(tuple(sorted((ia, ib))))
    return keys


def build_mcs_mapping(in_mol: Chem.Mol, tgt_mol: Chem.Mol) -> McsMapping:
    try:
        mcs = rdFMCS.FindMCS(
            [in_mol, tgt_mol],
            timeout=8,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
        )
    except Exception:
        return McsMapping()
    if not mcs.smartsString:
        return McsMapping()
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return McsMapping()

    in_matches = _substruct_matches(in_mol, patt)
    tgt_matches = _substruct_matches(tgt_mol, patt)
    if not in_matches or not tgt_matches:
        return McsMapping(smarts=mcs.smartsString)

    in_ranks = _canonical_ranks(in_mol)
    tgt_ranks = _canonical_ranks(tgt_mol)
    best: tuple[Any, dict[int, int], set[tuple[int, ...]]] | None = None
    for im in in_matches:
        for tm in tgt_matches:
            i2t = {im[k]: tm[k] for k in range(len(im))}
            keys = _region_keys_for_mapping(in_mol, tgt_mol, i2t)
            retained = _retained_bond_count(in_mol, tgt_mol, i2t)
            tie = tuple(
                (in_ranks[i], tgt_ranks[i2t[i]])
                for i in sorted(i2t, key=lambda x: in_ranks[x])
            )
            score = (-retained, len(keys), tie)
            if best is None or score < best[0]:
                best = (score, i2t, keys)
    if best is None:
        return McsMapping(smarts=mcs.smartsString)
    i2t = best[1]
    return McsMapping(
        input_to_target=dict(sorted(i2t.items())),
        target_to_input={v: k for k, v in i2t.items()},
        smarts=mcs.smartsString,
        retained_bonds=_retained_bond_count(in_mol, tgt_mol, i2t),
        changed_region_count=len(best[2]),
        mapping_status="exact",
    )


def _atom_desc(mol: Chem.Mol, idx: int) -> str:
    a = mol.GetAtomWithIdx(idx)
    sym = a.GetSymbol()
    if a.GetIsAromatic():
        return f"aromatic {sym}"
    if a.IsInRing():
        return f"ring {sym}"
    hyb = a.GetHybridization()
    if hyb == Chem.HybridizationType.SP2:
        return f"sp2 {sym}"
    if hyb == Chem.HybridizationType.SP:
        return f"sp {sym}"
    return f"aliphatic {sym}"


def _site_text(in_mol: Chem.Mol, anchors: set[int], fallback: str) -> str:
    if anchors:
        counts = Counter(_atom_desc(in_mol, a) for a in anchors)
        return ", ".join(f"{n}x {k}" if n > 1 else k for k, n in sorted(counts.items()))
    return fallback or "MCS-localized changed region"


def _fragment(
    mol: Chem.Mol, core_atoms: set[int], anchor_atoms: set[int]
) -> str | None:
    atoms = set(core_atoms) | set(anchor_atoms)
    if not atoms:
        return None
    if len(atoms) > 18:
        return None
    try:
        return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), canonical=True)
    except Exception:
        return None


def _target_atoms_for_input_atoms(mapping: McsMapping, atoms: set[int]) -> set[int]:
    return {mapping.input_to_target[a] for a in atoms if a in mapping.input_to_target}


def _check_text(
    row: dict[str, Any], diff: MoleculeDiff, step_idx: int, total: int
) -> str:
    task = row["task"]
    claim = row.get("target_claim", [])
    if task == "add_component":
        g = claim[0]["group"] if claim else diff.target_motif
        return f"{display_group(g)} count increases by 1 in the full molecule"
    if task == "del_component":
        g = claim[0]["group"] if claim else diff.target_motif
        return f"{display_group(g)} count decreases by 1 in the full molecule"
    if task == "sub_component":
        src = next((c["group"] for c in claim if c.get("delta") == -1), "source motif")
        tgt = next((c["group"] for c in claim if c.get("delta") == 1), "target motif")
        return f"{display_group(src)} is replaced by {display_group(tgt)} at the same parent molecule site"
    prop = next((c for c in claim if c.get("kind") == "property"), {})
    p = prop.get("property", task.upper())
    d = prop.get("direction", "requested direction")
    if total > 1:
        return f"local change {step_idx + 1}/{total} contributes to {p} {d}; verify on the complete molecule"
    return f"{p} moves in the requested direction on the complete molecule"


def _dedup_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        if item == "halogen" and any(
            x in seen for x in ("fluorine", "chlorine", "bromine", "iodine")
        ):
            continue
        if item in ("sulfide linker", "thioether linker") and (
            "sulfide linker" in seen or "thioether linker" in seen
        ):
            continue
        seen.add(key)
        out.append(item)
    return out


def preserve_motifs(diff: MoleculeDiff) -> list[str]:
    in_mol = mol_from_smiles(diff.input_smiles)
    tgt_mol = mol_from_smiles(diff.target_smiles)
    if in_mol is None or tgt_mol is None:
        return ["parent scaffold core", "unchanged ring/linker context"]
    target = diff.target_motif or ""
    priority = [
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
        "thioether",
        "sulfide",
        "F",
        "Cl",
        "Br",
        "I",
        "halo",
    ]
    items: list[str] = []
    for g in priority:
        if g == target:
            continue
        if chemically_filtered_count(in_mol, g) > 0 and chemically_filtered_count(
            in_mol, g
        ) == chemically_filtered_count(tgt_mol, g):
            items.append(display_group(g))
    if ring_count(in_mol) == ring_count(tgt_mol) and ring_count(in_mol) > 0:
        items.insert(0, "unchanged ring system")
    if (
        aromatic_ring_count(in_mol) == aromatic_ring_count(tgt_mol)
        and aromatic_ring_count(in_mol) > 0
    ):
        items.insert(0, "unchanged aromatic scaffold")
    items = _dedup_preserve(items)
    for fallback in (
        "parent scaffold core",
        "unchanged linker context",
        "unchanged non-edited substituents",
    ):
        if len(items) >= 2:
            break
        items.append(fallback)
    return items[:4]


def _global_status(statuses: list[str]) -> str:
    if not statuses:
        return "fallback_site"
    uniq = set(statuses)
    if uniq == {"exact"}:
        return "exact"
    if uniq == {"diffuse"}:
        return "diffuse"
    if "diffuse" in uniq:
        return "diffuse" if len(uniq) == 1 else "mixed"
    if uniq == {"fallback_site"}:
        return "fallback_site"
    return "mixed"


def _complexity(n_steps: int, status: str) -> tuple[str, bool]:
    if status == "diffuse":
        return "diffuse", n_steps > 3
    if n_steps <= 1:
        return "single_local", False
    if n_steps <= 3:
        return "multi_local", False
    return "complex_composite", True


def _fallback_anchor(diff: MoleculeDiff) -> str:
    if diff.composite_anchor:
        return diff.composite_anchor
    for matches, idx in (
        (diff.motif_matches_in_input, diff.edited_input_match_idx),
        (diff.motif_matches_in_target, diff.edited_target_match_idx),
    ):
        if matches:
            m = matches[idx] if idx is not None and idx < len(matches) else matches[0]
            if m.anchor_descs:
                return ", ".join(m.anchor_descs)
    return "MCS-localized changed region"


def build_local_diff(row: dict[str, Any], diff: MoleculeDiff) -> LocalDiffResult:
    in_mol = mol_from_smiles(diff.input_smiles)
    tgt_mol = mol_from_smiles(diff.target_smiles)
    fallback_anchor = _fallback_anchor(diff)
    if in_mol is None or tgt_mol is None:
        edit = LocalEdit(
            site=fallback_anchor,
            before=NOT_EXTRACTABLE,
            after=NOT_EXTRACTABLE,
            check="valid full-molecule SMILES matches the requested edit",
            status="fallback_site",
        )
        mapping = McsMapping()
        return LocalDiffResult(
            [edit],
            mapping,
            "fallback_site",
            ["fallback_site"],
            "single_local",
            False,
            ["parent scaffold core", "unchanged non-edited substituents"],
            1,
            fallback_anchor,
            "disambiguated",
        )

    mapping = build_mcs_mapping(in_mol, tgt_mol)
    i2t, t2i = mapping.input_to_target, mapping.target_to_input
    if not i2t:
        edit = LocalEdit(
            site=fallback_anchor,
            before=NOT_EXTRACTABLE,
            after=NOT_EXTRACTABLE,
            check=_check_text(row, diff, 0, 1),
            status="fallback_site",
        )
        status = "fallback_site"
        complexity, warn = _complexity(1, status)
        return LocalDiffResult(
            [edit],
            mapping,
            status,
            [status],
            complexity,
            warn,
            preserve_motifs(diff),
            1,
            fallback_anchor,
            "disambiguated",
        )

    in_unmapped = set(range(in_mol.GetNumAtoms())) - set(i2t)
    tgt_unmapped = set(range(tgt_mol.GetNumAtoms())) - set(t2i)
    regions: dict[tuple[int, ...], dict[str, Any]] = defaultdict(
        lambda: {"in_atoms": set(), "tgt_atoms": set(), "anchors": set(), "bonds": []}
    )

    for comp in _connected_components(in_mol, in_unmapped):
        anchors = {
            nb.GetIdx()
            for a in comp
            for nb in in_mol.GetAtomWithIdx(a).GetNeighbors()
            if nb.GetIdx() in i2t
        }
        key = tuple(sorted(anchors)) if anchors else tuple(sorted(comp))
        regions[key]["in_atoms"].update(comp)
        regions[key]["anchors"].update(anchors)

    for comp in _connected_components(tgt_mol, tgt_unmapped):
        anchors = {
            t2i[nb.GetIdx()]
            for a in comp
            for nb in tgt_mol.GetAtomWithIdx(a).GetNeighbors()
            if nb.GetIdx() in t2i
        }
        key = tuple(sorted(anchors)) if anchors else tuple(sorted(t2i.values()))
        regions[key]["tgt_atoms"].update(comp)
        regions[key]["anchors"].update(anchors)

    for ia, ib, desc in _changed_bonds(in_mol, tgt_mol, i2t, t2i):
        key = tuple(sorted((ia, ib)))
        regions[key]["in_atoms"].update((ia, ib))
        regions[key]["tgt_atoms"].update(
            _target_atoms_for_input_atoms(mapping, {ia, ib})
        )
        regions[key]["anchors"].update((ia, ib))
        regions[key]["bonds"].append(desc)

    if not regions:
        regions[(0,)]["anchors"].update(set(i2t.keys()) & {0})

    diffuse_mode = diff.target_motif == "composite_edit" and (
        len(regions) > 3 or len(in_unmapped | set()) + len(tgt_unmapped) > 12
    )
    ordered = sorted(
        regions.values(),
        key=lambda r: (
            min(_canonical_ranks(in_mol)[a] for a in r["anchors"])
            if r["anchors"]
            else 10**9,
            sorted(r["in_atoms"]),
            sorted(r["tgt_atoms"]),
        ),
    )
    total = len(ordered)
    edits: list[LocalEdit] = []
    for idx, reg in enumerate(ordered):
        anchors = set(reg["anchors"])
        site = _site_text(in_mol, anchors, fallback_anchor)
        if diffuse_mode:
            before = after = NOT_EXTRACTABLE
            status = "diffuse"
        else:
            before_core = set(reg["in_atoms"])
            after_core = set(reg["tgt_atoms"])
            before = _fragment(in_mol, before_core, anchors)
            target_anchors = _target_atoms_for_input_atoms(mapping, anchors)
            after = _fragment(tgt_mol, after_core, target_anchors)
            if before is None and after is None:
                status = "fallback_site"
                before = after = NOT_EXTRACTABLE
            else:
                status = (
                    "exact"
                    if before is not None and after is not None
                    else "fallback_site"
                )
                before = before or NOT_EXTRACTABLE
                after = after or NOT_EXTRACTABLE
        bond_suffix = ""
        if reg["bonds"]:
            bond_suffix = "; " + ", ".join(sorted(set(reg["bonds"])))
        edits.append(
            LocalEdit(
                site=site,
                before=before,
                after=after,
                check=_check_text(row, diff, idx, total) + bond_suffix,
                status=status,
                input_atoms=sorted(reg["in_atoms"]),
                target_atoms=sorted(reg["tgt_atoms"]),
                anchor_input_atoms=sorted(anchors),
                changed_bonds=sorted(set(reg["bonds"])),
            )
        )

    statuses = [e.status for e in edits]
    status = _global_status(statuses)
    complexity, warn = _complexity(len(edits), status)
    grounding = (
        diff.site_grounding_status
        if diff.site_grounding_status in ("unique", "disambiguated")
        else "disambiguated"
    )
    return LocalDiffResult(
        edits,
        mapping,
        status,
        statuses,
        complexity,
        warn,
        preserve_motifs(diff),
        len(edits),
        fallback_anchor,
        grounding,
    )
