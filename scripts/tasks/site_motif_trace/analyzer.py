from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Lipinski, rdFMCS, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
from x_r1.dsl.groups import GROUP_REGISTRY

DIFF_GROUPS = [
    "amide",
    "ester",
    "carboxyl",
    "ketone",
    "aldehyde",
    "hydroxyl",
    "amine",
    "nitro",
    "nitrile",
    "hydroxylamine",
    "ketone_acetyl",
    "thiol",
    "sulfide",
    "sulfoxide",
    "sulfone",
    "sulfinyl",
    "thioether",
    "F",
    "Cl",
    "Br",
    "I",
    "halo",
    "benzene_ring",
]

POLAR_GROUPS = {
    "amide",
    "ester",
    "carboxyl",
    "hydroxyl",
    "amine",
    "nitro",
    "carbonyl",
    "hydroxylamine",
    "ketone",
    "aldehyde",
    "sulfone",
    "sulfoxide",
    "sulfinyl",
    "thiol",
    "ketone_acetyl",
}

HALOGENS = {"F", "Cl", "Br", "I"}


@dataclass
class GroupMatch:
    group: str
    atom_indices: tuple[int, ...]
    anchor_atoms: tuple[int, ...]
    anchor_descs: tuple[str, ...]
    in_ring: bool
    ring_size_min: int | None


@dataclass
class MoleculeDiff:
    task: str
    input_smiles: str
    target_smiles: str
    in_groups: dict[str, int] = field(default_factory=dict)
    tgt_groups: dict[str, int] = field(default_factory=dict)
    group_delta: dict[str, int] = field(default_factory=dict)
    heavy_atom_delta: int = 0
    heteroatom_delta: int = 0
    ring_count_delta: int = 0
    aromatic_ring_delta: int = 0
    hba_delta: int = 0
    hbd_delta: int = 0
    logp_delta: float = 0.0
    mr_delta: float = 0.0
    qed_delta: float = 0.0
    mcs_atoms: int = 0
    removed_atom_count: int = 0
    added_atom_count: int = 0
    target_motif: str | None = None
    motif_matches_in_input: list[GroupMatch] = field(default_factory=list)
    motif_matches_in_target: list[GroupMatch] = field(default_factory=list)
    edited_input_match_idx: int | None = None
    edited_target_match_idx: int | None = None
    site_grounding_status: str = "ambiguous"
    chemistry_label_confidence: str = "medium"
    chemistry_label_issue: str = ""
    ambiguity_type: str = ""
    notes: list[str] = field(default_factory=list)
    sar_summary: str = ""
    composite_groups: list[tuple[str, int]] = field(default_factory=list)
    composite_anchor: str = ""
    edited_input_atoms: list[int] = field(default_factory=list)
    edited_target_atoms: list[int] = field(default_factory=list)
    canonical_site_label_str: str = ""
    motif_chemistry_note: str = ""


def mol_from_smiles(smi: str) -> Chem.Mol | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.SanitizeMol(m, catchErrors=True)
    return m


def count_smarts(mol: Chem.Mol, smarts: str) -> int:
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return 0
    return len(mol.GetSubstructMatches(patt, uniquify=True))


def group_counts(mol: Chem.Mol) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in DIFF_GROUPS:
        spec = GROUP_REGISTRY[name]
        out[name] = count_smarts(mol, spec.count_smarts)
    return out


_CHEM_FILTERS = {
    "sulfide": "[#6][#16X2H0;!a;!$([#16]=O);!$([#16][N,n]);!$([#16][P,p]);!$([#16][#16])][#6]",
    "thioether": "[#6][#16X2H0;!a;!$([#16]=O);!$([#16][N,n]);!$([#16][P,p]);!$([#16][#16])][#6]",
    "amine": ("[NX3;H1,H2;!$(NC=O);!$(N[#16]);!$(N[P,p]);!$(N[N+]=O);!a]"),
    "sulfone": "[#6;!$([#6]=O)][SX4](=[OX1])(=[OX1])[#6;!$([#6]=O)]",
    "sulfoxide": "[#6;!$([#6]=O)][SX3]([#6;!$([#6]=O)])=[OX1]",
    "hydroxyl": "[OX2H;!$(O[CX3]=O);!$(O[NX3]=O);!$(O[NX3+](=O))]",
}


def chemically_filtered_count(mol: Chem.Mol, group: str) -> int:
    pat = _CHEM_FILTERS.get(group)
    if pat is None:
        spec = GROUP_REGISTRY.get(group)
        if spec is None:
            return 0
        return count_smarts(mol, spec.count_smarts)
    return count_smarts(mol, pat)


def chemically_filtered_group_counts(mol: Chem.Mol) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in DIFF_GROUPS:
        out[g] = chemically_filtered_count(mol, g)
    return out


def classify_motif_chemistry(mol: Chem.Mol, match: "GroupMatch", group: str) -> str:
    if group == "amine":
        for a_idx in match.atom_indices:
            a = mol.GetAtomWithIdx(a_idx)
            if a.GetSymbol() != "N":
                continue
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "S":
                    n_dbl_o = sum(
                        1
                        for b in nb.GetBonds()
                        if b.GetOtherAtom(nb).GetSymbol() == "O"
                        and b.GetBondTypeAsDouble() == 2.0
                    )
                    if n_dbl_o >= 2:
                        return "sulfonamide_NH"
                    if n_dbl_o == 1:
                        return "sulfinamide_NH"
                    return "thiocarbamate_NH"
                if nb.GetSymbol() == "P":
                    return "phosphoramide_NH"
        return ""
    if group in ("sulfide", "thioether"):
        for a_idx in match.atom_indices:
            a = mol.GetAtomWithIdx(a_idx)
            if a.GetSymbol() != "S":
                continue
            if a.GetIsAromatic():
                return "aromatic_S"
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "P":
                    return "phosphorothioate_S"
                if nb.GetSymbol() == "N":
                    return "N_S_linkage"
            for b in a.GetBonds():
                if b.GetBondTypeAsDouble() == 2.0:
                    return "thione_S"
        return ""
    if group == "sulfone":
        for a_idx in match.atom_indices:
            a = mol.GetAtomWithIdx(a_idx)
            if a.GetSymbol() != "S":
                continue
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "N":
                    return "sulfonamide"
        return ""
    if group == "sulfoxide":
        for a_idx in match.atom_indices:
            a = mol.GetAtomWithIdx(a_idx)
            if a.GetSymbol() != "S":
                continue
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "N":
                    return "sulfinamide"
        return ""
    return ""


def find_group_matches_strict(mol: Chem.Mol, group: str) -> list["GroupMatch"]:
    pat = _CHEM_FILTERS.get(group)
    if pat is None:
        return find_group_matches(mol, group)
    patt = Chem.MolFromSmarts(pat)
    if patt is None:
        return find_group_matches(mol, group)
    out: list[GroupMatch] = []
    seen: set[tuple[int, ...]] = set()
    for match in mol.GetSubstructMatches(patt, uniquify=True):
        key = tuple(sorted(match))
        if key in seen:
            continue
        seen.add(key)
        anchors, anchor_descs = _match_anchor(mol, match)
        in_ring, ring_min = _is_match_in_ring(mol, match)
        out.append(
            GroupMatch(
                group=group,
                atom_indices=tuple(match),
                anchor_atoms=anchors,
                anchor_descs=anchor_descs,
                in_ring=in_ring,
                ring_size_min=ring_min,
            )
        )
    return out


def safe_descriptors(mol: Chem.Mol) -> dict[str, float]:
    try:
        logp = Crippen.MolLogP(mol)
    except Exception:
        logp = 0.0
    try:
        mr = Crippen.MolMR(mol)
    except Exception:
        mr = 0.0
    try:
        from rdkit.Chem import QED

        qed = QED.qed(mol)
    except Exception:
        qed = 0.0
    return {"logp": logp, "mr": mr, "qed": qed}


def heavy_atom_count(mol: Chem.Mol) -> int:
    return mol.GetNumHeavyAtoms()


def heteroatom_count(mol: Chem.Mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))


def ring_count(mol: Chem.Mol) -> int:
    return rdMolDescriptors.CalcNumRings(mol)


def aromatic_ring_count(mol: Chem.Mol) -> int:
    return rdMolDescriptors.CalcNumAromaticRings(mol)


def hba(mol: Chem.Mol) -> int:
    return Lipinski.NumHAcceptors(mol)


def hbd(mol: Chem.Mol) -> int:
    return Lipinski.NumHDonors(mol)


def _atom_anchor_desc(mol: Chem.Mol, atom_idx: int, exclude: set[int]) -> str | None:
    if atom_idx in exclude:
        return None
    a = mol.GetAtomWithIdx(atom_idx)
    sym = a.GetSymbol()
    aromatic = a.GetIsAromatic()
    in_ring = a.IsInRing()
    if aromatic:
        return f"aromatic {sym}"
    if in_ring:
        hyb = a.GetHybridization()
        if hyb == Chem.HybridizationType.SP2:
            return f"sp2 ring {sym}"
        return f"ring {sym}"
    hyb = a.GetHybridization()
    if hyb == Chem.HybridizationType.SP2:
        return f"sp2 {sym}"
    if hyb == Chem.HybridizationType.SP:
        return f"sp {sym}"
    return f"aliphatic {sym}"


def _match_anchor(
    mol: Chem.Mol, match_atoms: tuple[int, ...], exclude_atoms: set[int] | None = None
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    match_set = set(match_atoms)
    skip = match_set | set(exclude_atoms or [])
    anchor_atoms: list[int] = []
    anchor_descs: list[str] = []
    for a_idx in match_atoms:
        for nb in mol.GetAtomWithIdx(a_idx).GetNeighbors():
            if nb.GetAtomicNum() == 1:
                continue
            nb_idx = nb.GetIdx()
            if nb_idx in skip or nb_idx in anchor_atoms:
                continue
            desc = _atom_anchor_desc(mol, nb_idx, match_set)
            if desc is None:
                continue
            anchor_atoms.append(nb_idx)
            anchor_descs.append(desc)
    return tuple(anchor_atoms), tuple(anchor_descs)


def _is_match_in_ring(mol: Chem.Mol, atoms: tuple[int, ...]) -> tuple[bool, int | None]:
    ring_info = mol.GetRingInfo()
    in_ring = any(mol.GetAtomWithIdx(i).IsInRing() for i in atoms)
    sizes = []
    for ring in ring_info.AtomRings():
        if any(i in atoms for i in ring):
            sizes.append(len(ring))
    return in_ring, (min(sizes) if sizes else None)


def find_group_matches(mol: Chem.Mol, group_name: str) -> list[GroupMatch]:
    spec = GROUP_REGISTRY.get(group_name)
    if spec is None:
        return []
    smarts_list = spec.edit_smarts or (spec.count_smarts,)
    seen: set[tuple[int, ...]] = set()
    out: list[GroupMatch] = []
    for sm in smarts_list:
        patt = Chem.MolFromSmarts(sm)
        if patt is None:
            continue
        for match in mol.GetSubstructMatches(patt, uniquify=True):
            key = tuple(sorted(match))
            if key in seen:
                continue
            seen.add(key)
            anchors, anchor_descs = _match_anchor(mol, match)
            in_ring, ring_min = _is_match_in_ring(mol, match)
            out.append(
                GroupMatch(
                    group=group_name,
                    atom_indices=tuple(match),
                    anchor_atoms=anchors,
                    anchor_descs=anchor_descs,
                    in_ring=in_ring,
                    ring_size_min=ring_min,
                )
            )
    return out


STRUCT_TASKS = {"add_component", "del_component", "sub_component"}
OPT_TASKS = {"logp", "mr", "qed"}


def _claim_groups(target_claim: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "target_group": None,
        "source_group": None,
        "delta": None,
        "property": None,
        "direction": None,
    }
    for c in target_claim:
        if c["kind"] == "group_count":
            d = c.get("delta", 0)
            if d > 0:
                out["target_group"] = c["group"]
                out["delta"] = d
            elif d < 0:
                out["source_group"] = c["group"]
                out["delta"] = d
        elif c["kind"] == "property":
            out["property"] = c["property"]
            out["direction"] = c["direction"]
    return out


REFRACTIVE_GROUPS = {"benzene_ring", "F", "Cl", "Br", "I", "halo"}


def _alignment_score(group: str, delta: int, prop: str, direction: str) -> int:
    prop = (prop or "").lower()
    if delta == 0:
        return 0
    is_drop = delta < 0
    if prop == "logp":
        if direction == "increase":
            if group in POLAR_GROUPS and is_drop:
                return 3
            if group in REFRACTIVE_GROUPS and not is_drop:
                return 2
            if group in POLAR_GROUPS and not is_drop:
                return -3
            if group in REFRACTIVE_GROUPS and is_drop:
                return -2
            return 0
        if direction == "decrease":
            if group in POLAR_GROUPS and not is_drop:
                return 3
            if group in REFRACTIVE_GROUPS and is_drop:
                return 2
            if group in POLAR_GROUPS and is_drop:
                return -3
            if group in REFRACTIVE_GROUPS and not is_drop:
                return -2
            return 0
    if prop == "mr":
        if direction == "increase":
            if group == "benzene_ring" and not is_drop:
                return 4
            if group in {"I", "Br"} and not is_drop:
                return 3
            if group in REFRACTIVE_GROUPS and not is_drop:
                return 2
            if group in POLAR_GROUPS and not is_drop:
                return 1
            if not is_drop:
                return 1
            return -2
        if direction == "decrease":
            if group == "benzene_ring" and is_drop:
                return 4
            if group in {"I", "Br"} and is_drop:
                return 3
            if group in REFRACTIVE_GROUPS and is_drop:
                return 2
            if group in POLAR_GROUPS and is_drop:
                return 1
            if is_drop:
                return 1
            return -2
    if prop == "qed":
        if direction == "increase":
            return 1 + (1 if group == "benzene_ring" else 0)
        if direction == "decrease":
            return 1 + (1 if group == "benzene_ring" else 0)
    return 0


def _dominant_diff_group(
    diff: dict[str, int],
    prop: str,
    direction: str,
    in_mol: "Chem.Mol | None" = None,
    tgt_mol: "Chem.Mol | None" = None,
) -> tuple[str | None, int, int]:
    items = [(g, d) for g, d in diff.items() if d != 0]
    if not items:
        return None, 0, 0
    if in_mol is not None and tgt_mol is not None:
        in_strict = chemically_filtered_group_counts(in_mol)
        tgt_strict = chemically_filtered_group_counts(tgt_mol)
        filtered: list[tuple[str, int]] = []
        for g, d in items:
            if g in _CHEM_FILTERS:
                strict_d = tgt_strict.get(g, 0) - in_strict.get(g, 0)
                if strict_d == 0:
                    continue
                filtered.append((g, strict_d))
            else:
                filtered.append((g, d))
        if filtered:
            items = filtered
    scored = []
    for g, d in items:
        score = _alignment_score(g, d, prop, direction)
        scored.append((score, abs(d), g, d))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    best_score, _, g, d = scored[0]
    return g, d, best_score


def edited_atoms_via_mcs(
    in_mol: Chem.Mol, tgt_mol: Chem.Mol
) -> tuple[set[int], set[int]]:
    try:
        mcs = rdFMCS.FindMCS(
            [in_mol, tgt_mol],
            timeout=5,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
        )
    except Exception:
        return set(), set()
    if not mcs.smartsString:
        return set(), set()
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return set(), set()
    in_match = in_mol.GetSubstructMatch(patt)
    tgt_match = tgt_mol.GetSubstructMatch(patt)
    in_changed = set(range(in_mol.GetNumAtoms())) - set(in_match)
    tgt_changed = set(range(tgt_mol.GetNumAtoms())) - set(tgt_match)
    return in_changed, tgt_changed


def pick_match_by_mcs_overlap(
    matches: list[GroupMatch], changed_atoms: set[int]
) -> int | None:
    if not matches or not changed_atoms:
        return None
    best = (-1, None)
    for i, m in enumerate(matches):
        overlap = len(set(m.atom_indices) & changed_atoms)
        if overlap > best[0]:
            best = (overlap, i)
    if best[0] > 0:
        return best[1]
    return None


def pick_match_by_neighbor_overlap(
    mol: Chem.Mol, matches: list[GroupMatch], changed_atoms: set[int]
) -> int | None:
    if not matches or not changed_atoms:
        return None
    best = (-1, None)
    for i, m in enumerate(matches):
        nbr_set: set[int] = set()
        for a in m.atom_indices:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                nbr_set.add(nb.GetIdx())
        overlap = len(nbr_set & changed_atoms)
        if overlap > best[0]:
            best = (overlap, i)
    return best[1] if best[0] > 0 else None


def extended_anchor_phrase(mol: Chem.Mol, match: GroupMatch, radius: int = 3) -> str:
    seen = set(match.atom_indices)
    layers: list[set[int]] = [set(match.atom_indices)]
    for _ in range(radius):
        frontier = set()
        for a in layers[-1]:
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    continue
                if nb.GetIdx() in seen:
                    continue
                frontier.add(nb.GetIdx())
                seen.add(nb.GetIdx())
        if not frontier:
            break
        layers.append(frontier)
    shell_atoms = sorted(seen - set(match.atom_indices))
    if not shell_atoms:
        return "no labeled extended neighbors"
    hetero = Counter()
    rings = 0
    aromatic_rings = 0
    fg_hits: list[str] = []
    ring_info = mol.GetRingInfo()
    seen_rings: set[tuple[int, ...]] = set()
    for a_idx in shell_atoms:
        a = mol.GetAtomWithIdx(a_idx)
        if a.GetAtomicNum() not in (6, 1):
            hetero[a.GetSymbol()] += 1
    for ring in ring_info.AtomRings():
        if any(i in seen for i in ring):
            key = tuple(sorted(ring))
            if key in seen_rings:
                continue
            seen_rings.add(key)
            rings += 1
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                aromatic_rings += 1
    for fg in (
        "amide",
        "ester",
        "carboxyl",
        "amine",
        "hydroxyl",
        "nitro",
        "nitrile",
        "ketone",
        "sulfide",
        "thioether",
        "benzene_ring",
    ):
        spec = GROUP_REGISTRY.get(fg)
        if not spec:
            continue
        for sm in spec.edit_smarts or (spec.count_smarts,):
            patt = Chem.MolFromSmarts(sm)
            if patt is None:
                continue
            for m in mol.GetSubstructMatches(patt, uniquify=True):
                if any(i in seen and i not in match.atom_indices for i in m):
                    if display_group(fg) not in fg_hits:
                        fg_hits.append(display_group(fg))
                    break
    parts: list[str] = []
    if rings:
        parts.append(
            f"surrounded by {rings} ring(s)"
            + (f" ({aromatic_rings} aromatic)" if aromatic_rings else "")
        )
    if hetero:
        parts.append(
            "nearby heteroatoms: "
            + ", ".join(f"{k}×{v}" for k, v in sorted(hetero.items()))
        )
    if fg_hits:
        parts.append("nearby groups: " + ", ".join(fg_hits[:4]))
    if not parts:
        parts.append("aliphatic carbon environment only")
    return "; ".join(parts)


def _describe_atom_set(mol: Chem.Mol, atoms: set[int]) -> str:
    if not atoms:
        return "no atoms in this region"
    counts: Counter = Counter()
    aromatic = 0
    in_ring = 0
    for a_idx in atoms:
        a = mol.GetAtomWithIdx(a_idx)
        counts[a.GetSymbol()] += 1
        aromatic += int(a.GetIsAromatic())
        in_ring += int(a.IsInRing())
    parts = [f"{v}×{k}" for k, v in sorted(counts.items())]
    flags = []
    if aromatic:
        flags.append(f"{aromatic} aromatic")
    if in_ring:
        flags.append(f"{in_ring} in-ring")
    out = ", ".join(parts)
    if flags:
        out += f" ({', '.join(flags)})"
    return out


def _composite_anchor(
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    in_changed: set[int],
    tgt_changed: set[int],
    composite_groups: list[tuple[str, int]],
) -> str:
    in_desc = (
        _describe_atom_set(in_mol, in_changed) if in_changed else "no atoms removed"
    )
    tgt_desc = (
        _describe_atom_set(tgt_mol, tgt_changed) if tgt_changed else "no atoms added"
    )
    grp_parts: list[str] = []
    for g, d in composite_groups[:6]:
        label = display_group(g)
        sign = "+" if d > 0 else ""
        grp_parts.append(f"{label} {sign}{d}")
    grp_text = "; ".join(grp_parts) if grp_parts else "no functional-group counts moved"
    return (
        f"changed region in input ({len(in_changed)} atom(s): {in_desc}); "
        f"in target ({len(tgt_changed)} atom(s): {tgt_desc}); "
        f"functional-group deltas: {grp_text}"
    )


def canonical_site_label(mol: Chem.Mol, match: GroupMatch) -> str:
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
        canon_idx = min(ranks[i] for i in match.atom_indices)
    except Exception:
        canon_idx = min(match.atom_indices)
    return f"canonical-rank-{canon_idx}"


def _atom_signature(
    mol: Chem.Mol, atom_idx: int, radius: int = 1, exclude: set[int] | None = None
) -> tuple:
    exclude = set(exclude or [])
    a = mol.GetAtomWithIdx(atom_idx)
    nbr_sigs = []
    for nb in a.GetNeighbors():
        if nb.GetAtomicNum() == 1 or nb.GetIdx() in exclude:
            continue
        bond = mol.GetBondBetweenAtoms(atom_idx, nb.GetIdx())
        bt = bond.GetBondTypeAsDouble() if bond else 1.0
        if radius <= 1:
            nbr_sigs.append(
                (nb.GetSymbol(), int(nb.GetIsAromatic()), int(nb.IsInRing()), bt)
            )
        else:
            sub_exclude = exclude | {atom_idx}
            inner = _atom_signature(mol, nb.GetIdx(), radius - 1, sub_exclude)
            nbr_sigs.append(
                (nb.GetSymbol(), int(nb.GetIsAromatic()), int(nb.IsInRing()), bt, inner)
            )
    return (
        a.GetSymbol(),
        int(a.GetIsAromatic()),
        int(a.IsInRing()),
        a.GetDegree(),
        tuple(sorted(nbr_sigs)),
    )


def _match_signature(mol: Chem.Mol, match: GroupMatch, radius: int = 1) -> tuple:
    match_set = set(match.atom_indices)
    return tuple(
        sorted(
            _atom_signature(mol, i, radius=radius, exclude=match_set)
            for i in match.atom_indices
        )
    )


def _identify_edited_input_idx(
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    in_matches: list[GroupMatch],
    tgt_matches: list[GroupMatch],
) -> int | None:
    if not in_matches:
        return None
    if len(in_matches) == 1:
        return 0
    for radius in (1, 2):
        tgt_sigs = Counter(
            _match_signature(tgt_mol, m, radius=radius) for m in tgt_matches
        )
        in_sigs = [
            (_match_signature(in_mol, m, radius=radius), idx)
            for idx, m in enumerate(in_matches)
        ]
        sig_count = Counter(sig for sig, _ in in_sigs)
        for sig, idx in in_sigs:
            if sig_count[sig] - tgt_sigs.get(sig, 0) > 0:
                return idx
    return None


def _identify_added_target_idx(
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    in_matches: list[GroupMatch],
    tgt_matches: list[GroupMatch],
) -> int | None:
    if not tgt_matches:
        return None
    if len(tgt_matches) == 1:
        return 0
    for radius in (1, 2):
        in_sigs = Counter(
            _match_signature(in_mol, m, radius=radius) for m in in_matches
        )
        tgt_sigs = [
            (_match_signature(tgt_mol, m, radius=radius), idx)
            for idx, m in enumerate(tgt_matches)
        ]
        sig_count = Counter(sig for sig, _ in tgt_sigs)
        for sig, idx in tgt_sigs:
            if sig_count[sig] - in_sigs.get(sig, 0) > 0:
                return idx
    return None


def _diff_bits(diff: "MoleculeDiff") -> dict[str, str]:
    bits: dict[str, str] = {}
    if diff.heavy_atom_delta != 0:
        bits["heavy_atoms"] = (
            f"heavy-atom count {'increases' if diff.heavy_atom_delta > 0 else 'decreases'} by {abs(diff.heavy_atom_delta)}"
        )
    if diff.aromatic_ring_delta != 0:
        bits["aromatic"] = (
            f"aromatic ring count {'increases' if diff.aromatic_ring_delta > 0 else 'decreases'} by {abs(diff.aromatic_ring_delta)}"
        )
    elif diff.ring_count_delta != 0:
        bits["rings"] = (
            f"ring count {'increases' if diff.ring_count_delta > 0 else 'decreases'} by {abs(diff.ring_count_delta)}"
        )
    halo_delta = sum(diff.group_delta.get(h, 0) for h in HALOGENS)
    if halo_delta != 0:
        bits["halogen"] = (
            f"halogen count {'increases' if halo_delta > 0 else 'decreases'} by {abs(halo_delta)}"
        )
    polar_signal = diff.hba_delta + diff.hbd_delta
    if polar_signal != 0:
        bits["polar"] = (
            f"polar heteroatom burden {'decreases' if polar_signal < 0 else 'increases'}"
        )
    if diff.hba_delta != 0:
        bits["hba"] = (
            f"HBA {'increases' if diff.hba_delta > 0 else 'decreases'} by {abs(diff.hba_delta)}"
        )
    if diff.hbd_delta != 0:
        bits["hbd"] = (
            f"HBD {'increases' if diff.hbd_delta > 0 else 'decreases'} by {abs(diff.hbd_delta)}"
        )
    return bits


_SAR_ORDER = {
    "logp": ["polar", "hba", "hbd", "halogen", "aromatic", "rings", "heavy_atoms"],
    "mr": ["heavy_atoms", "aromatic", "rings", "halogen", "polar", "hba", "hbd"],
    "qed": ["heavy_atoms", "aromatic", "rings", "polar", "halogen", "hba", "hbd"],
}


def _sar_summary(diff: "MoleculeDiff", prop: str, direction: str) -> str:
    bits = _diff_bits(diff)
    order = _SAR_ORDER.get((prop or "").lower(), list(bits.keys()))
    out: list[str] = []
    for k in order:
        if k in bits:
            out.append(bits[k])
    for k, v in bits.items():
        if v not in out:
            out.append(v)
    return "; ".join(out)


def proxy_supports_direction(diff: "MoleculeDiff", prop: str, direction: str) -> bool:
    p = (prop or "").lower()
    if p == "logp":
        polar = diff.hba_delta + diff.hbd_delta
        halo = sum(diff.group_delta.get(h, 0) for h in HALOGENS)
        if direction == "increase":
            return polar < 0 or halo > 0 or (diff.aromatic_ring_delta > 0)
        if direction == "decrease":
            return polar > 0 or halo < 0 or (diff.aromatic_ring_delta < 0)
    if p == "mr":
        halo = sum(diff.group_delta.get(h, 0) for h in HALOGENS)
        if direction == "increase":
            return (
                diff.heavy_atom_delta > 0
                or diff.aromatic_ring_delta > 0
                or halo > 0
                or diff.mr_delta > 0
            )
        if direction == "decrease":
            return (
                diff.heavy_atom_delta < 0
                or diff.aromatic_ring_delta < 0
                or halo < 0
                or diff.mr_delta < 0
            )
    if p == "qed":
        if direction == "increase":
            return diff.qed_delta > 0
        if direction == "decrease":
            return diff.qed_delta < 0
    return False


def analyze(row: dict[str, Any]) -> MoleculeDiff:
    in_smi = row["input_smiles"]
    tgt_smi = row["target_smiles"]
    task = row["task"]
    target_claim = row.get("target_claim", [])

    in_mol = mol_from_smiles(in_smi)
    tgt_mol = mol_from_smiles(tgt_smi)
    diff = MoleculeDiff(task=task, input_smiles=in_smi, target_smiles=tgt_smi)

    if in_mol is None or tgt_mol is None:
        diff.notes.append("smiles_parse_failure")
        diff.site_grounding_status = "ambiguous"
        diff.chemistry_label_confidence = "low"
        diff.chemistry_label_issue = "input or target smiles failed to parse"
        return diff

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

    claim = _claim_groups(target_claim)
    if task in STRUCT_TASKS:
        _resolve_struct_motif(diff, in_mol, tgt_mol, task, claim)
    else:
        _resolve_opt_motif(diff, in_mol, tgt_mol, task, claim)

    return diff


def _resolve_struct_motif(
    diff: MoleculeDiff,
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    task: str,
    claim: dict[str, Any],
) -> None:
    if task == "add_component":
        group = claim["target_group"]
        diff.target_motif = group
        diff.motif_matches_in_input = find_group_matches(in_mol, group) if group else []
        diff.motif_matches_in_target = (
            find_group_matches(tgt_mol, group) if group else []
        )
        if not group:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = "no target_group in claim"
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "scaffold_composite"
            return
        if not diff.motif_matches_in_target:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = f"no instance of added {group} found in target"
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "scaffold_composite"
            return
        diff.edited_target_match_idx = _identify_added_target_idx(
            in_mol, tgt_mol, diff.motif_matches_in_input, diff.motif_matches_in_target
        )
        if (
            diff.edited_target_match_idx is None
            and len(diff.motif_matches_in_target) > 1
        ):
            _, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
            diff.edited_target_atoms = sorted(tgt_changed)
            via_mcs = pick_match_by_mcs_overlap(
                diff.motif_matches_in_target, tgt_changed
            )
            if via_mcs is None:
                via_mcs = pick_match_by_neighbor_overlap(
                    tgt_mol, diff.motif_matches_in_target, tgt_changed
                )
            diff.edited_target_match_idx = via_mcs
        if not diff.edited_target_atoms:
            _, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
            diff.edited_target_atoms = sorted(tgt_changed)
        if diff.edited_target_match_idx is not None and diff.motif_matches_in_target:
            m = diff.motif_matches_in_target[diff.edited_target_match_idx]
            exclude_atoms = set(diff.edited_target_atoms) - set(m.atom_indices)
            anchors, anchor_descs = _match_anchor(
                tgt_mol, m.atom_indices, exclude_atoms=exclude_atoms
            )
            in_ring, ring_min = _is_match_in_ring(tgt_mol, m.atom_indices)
            diff.motif_matches_in_target[diff.edited_target_match_idx] = GroupMatch(
                group=m.group,
                atom_indices=m.atom_indices,
                anchor_atoms=anchors,
                anchor_descs=anchor_descs,
                in_ring=in_ring,
                ring_size_min=ring_min,
            )
        n_existing = len(diff.motif_matches_in_target)
        if n_existing <= 1:
            diff.site_grounding_status = "unique"
        elif diff.edited_target_match_idx is not None:
            diff.site_grounding_status = "disambiguated"
        else:
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "symmetry_equivalent"
            diff.chemistry_label_issue = (
                f"{n_existing} symmetric {group} sites in target — cannot uniquely "
                f"locate the freshly added one from local neighborhoods or MCS overlap"
            )
        diff.chemistry_label_confidence = "high"
        if diff.motif_matches_in_target and diff.edited_target_match_idx is not None:
            diff.motif_chemistry_note = classify_motif_chemistry(
                tgt_mol,
                diff.motif_matches_in_target[diff.edited_target_match_idx],
                group,
            )
        elif diff.motif_matches_in_target:
            diff.motif_chemistry_note = classify_motif_chemistry(
                tgt_mol, diff.motif_matches_in_target[0], group
            )
    elif task == "del_component":
        group = claim["source_group"]
        diff.target_motif = group
        diff.motif_matches_in_input = find_group_matches(in_mol, group) if group else []
        diff.motif_matches_in_target = (
            find_group_matches(tgt_mol, group) if group else []
        )
        if not group:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = "no source_group in claim"
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "scaffold_composite"
            return
        if not diff.motif_matches_in_input:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = f"no instance of {group} found in input"
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "scaffold_composite"
            return
        diff.edited_input_match_idx = _identify_edited_input_idx(
            in_mol, tgt_mol, diff.motif_matches_in_input, diff.motif_matches_in_target
        )
        if diff.edited_input_match_idx is None and len(diff.motif_matches_in_input) > 1:
            in_changed, _ = edited_atoms_via_mcs(in_mol, tgt_mol)
            diff.edited_input_atoms = sorted(in_changed)
            via_mcs = pick_match_by_mcs_overlap(diff.motif_matches_in_input, in_changed)
            if via_mcs is None:
                via_mcs = pick_match_by_neighbor_overlap(
                    in_mol, diff.motif_matches_in_input, in_changed
                )
            diff.edited_input_match_idx = via_mcs
        n_input = len(diff.motif_matches_in_input)
        if n_input == 1:
            diff.site_grounding_status = "unique"
        elif diff.edited_input_match_idx is not None:
            diff.site_grounding_status = "disambiguated"
        else:
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "symmetry_equivalent"
            diff.chemistry_label_issue = (
                f"{n_input} symmetric {group} sites in input — even MCS overlap "
                f"cannot uniquely identify which one is removed"
            )
        diff.chemistry_label_confidence = "high"
        if diff.motif_matches_in_input and diff.edited_input_match_idx is not None:
            diff.motif_chemistry_note = classify_motif_chemistry(
                in_mol, diff.motif_matches_in_input[diff.edited_input_match_idx], group
            )
        elif diff.motif_matches_in_input:
            diff.motif_chemistry_note = classify_motif_chemistry(
                in_mol, diff.motif_matches_in_input[0], group
            )
    elif task == "sub_component":
        src = claim["source_group"]
        tgt = claim["target_group"]
        diff.target_motif = src
        diff.motif_matches_in_input = find_group_matches(in_mol, src) if src else []
        diff.motif_matches_in_target = find_group_matches(tgt_mol, tgt) if tgt else []
        if not src or not tgt:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = "incomplete substitution claim"
            diff.site_grounding_status = "ambiguous"
            return
        if not diff.motif_matches_in_input and src == "halo":
            for member in ("F", "Cl", "Br", "I"):
                diff.motif_matches_in_input.extend(find_group_matches(in_mol, member))
        if not diff.motif_matches_in_input:
            diff.chemistry_label_confidence = "low"
            diff.chemistry_label_issue = f"no instance of source {src} found"
            diff.site_grounding_status = "ambiguous"
            return
        src_in_target = find_group_matches(tgt_mol, src) if src else []
        if src == "halo":
            for member in ("F", "Cl", "Br", "I"):
                src_in_target.extend(find_group_matches(tgt_mol, member))
        diff.edited_input_match_idx = _identify_edited_input_idx(
            in_mol, tgt_mol, diff.motif_matches_in_input, src_in_target
        )
        if diff.edited_input_match_idx is None and len(diff.motif_matches_in_input) > 1:
            in_changed, _ = edited_atoms_via_mcs(in_mol, tgt_mol)
            diff.edited_input_atoms = sorted(in_changed)
            via_mcs = pick_match_by_mcs_overlap(diff.motif_matches_in_input, in_changed)
            if via_mcs is None:
                via_mcs = pick_match_by_neighbor_overlap(
                    in_mol, diff.motif_matches_in_input, in_changed
                )
            diff.edited_input_match_idx = via_mcs
        n_input = len(diff.motif_matches_in_input)
        if n_input == 1:
            diff.site_grounding_status = "unique"
        elif diff.edited_input_match_idx is not None:
            diff.site_grounding_status = "disambiguated"
        else:
            diff.site_grounding_status = "ambiguous"
            diff.ambiguity_type = "symmetry_equivalent"
            diff.chemistry_label_issue = (
                f"{n_input} symmetric {src} sites in input — even MCS overlap "
                f"cannot uniquely identify which one is substituted"
            )
        diff.chemistry_label_confidence = "high"
        if diff.motif_matches_in_input and diff.edited_input_match_idx is not None:
            diff.motif_chemistry_note = classify_motif_chemistry(
                in_mol, diff.motif_matches_in_input[diff.edited_input_match_idx], src
            )
        elif diff.motif_matches_in_input:
            diff.motif_chemistry_note = classify_motif_chemistry(
                in_mol, diff.motif_matches_in_input[0], src
            )


def _resolve_opt_motif(
    diff: MoleculeDiff,
    in_mol: Chem.Mol,
    tgt_mol: Chem.Mol,
    task: str,
    claim: dict[str, Any],
) -> None:
    prop = (claim.get("property") or task).lower()
    direction = claim.get("direction", "")

    g, d, score = _dominant_diff_group(
        diff.group_delta, prop, direction, in_mol=in_mol, tgt_mol=tgt_mol
    )
    diff.target_motif = g
    diff.chemistry_label_confidence = "high"

    in_strict = chemically_filtered_group_counts(in_mol)
    tgt_strict = chemically_filtered_group_counts(tgt_mol)
    nonzero: list[tuple[str, int]] = []
    for gn, lenient_d in diff.group_delta.items():
        if lenient_d == 0:
            continue
        strict_d = tgt_strict.get(gn, 0) - in_strict.get(gn, 0)
        if gn in _CHEM_FILTERS and strict_d == 0:
            continue
        nonzero.append((gn, strict_d if gn in _CHEM_FILTERS else lenient_d))
    nonzero.sort(key=lambda x: (-abs(x[1]), x[0]))
    diff.composite_groups = nonzero

    if g is None or score <= 0:
        in_changed, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
        diff.edited_input_atoms = sorted(in_changed)
        diff.edited_target_atoms = sorted(tgt_changed)
        diff.target_motif = "composite_edit"
        diff.composite_anchor = _composite_anchor(
            in_mol, tgt_mol, in_changed, tgt_changed, diff.composite_groups
        )
        diff.sar_summary = _sar_summary(diff, prop, direction)
        if g is None:
            diff.chemistry_label_issue = (
                "no single dominant motif explains the diff; described as a composite "
                "scaffold-level edit grounded by MCS-derived changed atoms"
            )
            diff.ambiguity_type = "scaffold_composite"
        else:
            diff.chemistry_label_issue = (
                f"dominant group {g} (delta={d:+d}) does not cleanly support "
                f"{prop.upper()} {direction}; described as a composite property-level edit "
                f"grounded by MCS-derived changed atoms"
            )
            diff.ambiguity_type = "property_composite"
        diff.site_grounding_status = "disambiguated"
        return

    diff.motif_matches_in_input = find_group_matches(in_mol, g)
    diff.motif_matches_in_target = find_group_matches(tgt_mol, g)
    if d < 0:
        ref_matches = diff.motif_matches_in_input
        diff.edited_input_match_idx = _identify_edited_input_idx(
            in_mol, tgt_mol, diff.motif_matches_in_input, diff.motif_matches_in_target
        )
    else:
        ref_matches = diff.motif_matches_in_target
        diff.edited_target_match_idx = _identify_added_target_idx(
            in_mol, tgt_mol, diff.motif_matches_in_input, diff.motif_matches_in_target
        )

    n = len(ref_matches)
    if n == 0:
        diff.chemistry_label_confidence = "low"
        diff.chemistry_label_issue = f"dominant group {g} not findable in expected mol"
        diff.site_grounding_status = "ambiguous"
        return
    edited_idx = diff.edited_input_match_idx if d < 0 else diff.edited_target_match_idx
    if edited_idx is None and n > 1:
        in_changed, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
        if d < 0:
            diff.edited_input_atoms = sorted(in_changed)
            via_mcs = pick_match_by_mcs_overlap(diff.motif_matches_in_input, in_changed)
            if via_mcs is None:
                via_mcs = pick_match_by_neighbor_overlap(
                    in_mol, diff.motif_matches_in_input, in_changed
                )
            diff.edited_input_match_idx = via_mcs
            edited_idx = via_mcs
        else:
            diff.edited_target_atoms = sorted(tgt_changed)
            via_mcs = pick_match_by_mcs_overlap(
                diff.motif_matches_in_target, tgt_changed
            )
            if via_mcs is None:
                via_mcs = pick_match_by_neighbor_overlap(
                    tgt_mol, diff.motif_matches_in_target, tgt_changed
                )
            diff.edited_target_match_idx = via_mcs
            edited_idx = via_mcs

    if n == 1:
        diff.site_grounding_status = "unique"
    elif edited_idx is not None:
        diff.site_grounding_status = "disambiguated"
    else:
        diff.site_grounding_status = "ambiguous"
        diff.ambiguity_type = "symmetry_equivalent"
        diff.chemistry_label_issue = f"{n} symmetric {g} sites — even MCS overlap cannot uniquely identify which one is edited"

    if d < 0 and diff.motif_matches_in_input:
        idx = (
            diff.edited_input_match_idx
            if diff.edited_input_match_idx is not None
            else 0
        )
        diff.motif_chemistry_note = classify_motif_chemistry(
            in_mol, diff.motif_matches_in_input[idx], g
        )
    elif d >= 0 and diff.motif_matches_in_target:
        idx = (
            diff.edited_target_match_idx
            if diff.edited_target_match_idx is not None
            else 0
        )
        diff.motif_chemistry_note = classify_motif_chemistry(
            tgt_mol, diff.motif_matches_in_target[idx], g
        )

    if not diff.edited_input_atoms and not diff.edited_target_atoms:
        in_changed, tgt_changed = edited_atoms_via_mcs(in_mol, tgt_mol)
        diff.edited_input_atoms = sorted(in_changed)
        diff.edited_target_atoms = sorted(tgt_changed)
    ref_mol = in_mol if d < 0 else tgt_mol
    ref_changed = set(diff.edited_input_atoms if d < 0 else diff.edited_target_atoms)
    matches_ref = diff.motif_matches_in_input if d < 0 else diff.motif_matches_in_target
    edited_idx_ref = (
        diff.edited_input_match_idx if d < 0 else diff.edited_target_match_idx
    )
    if matches_ref and edited_idx_ref is not None:
        m = matches_ref[edited_idx_ref]
        exclude_atoms = ref_changed - set(m.atom_indices)
        anchors, anchor_descs = _match_anchor(
            ref_mol, m.atom_indices, exclude_atoms=exclude_atoms
        )
        in_ring, ring_min = _is_match_in_ring(ref_mol, m.atom_indices)
        matches_ref[edited_idx_ref] = GroupMatch(
            group=m.group,
            atom_indices=m.atom_indices,
            anchor_atoms=anchors,
            anchor_descs=anchor_descs,
            in_ring=in_ring,
            ring_size_min=ring_min,
        )

    diff.sar_summary = _sar_summary(diff, prop, direction)


def display_group(name: str) -> str:
    label = {
        "amide": "amide",
        "ester": "ester carbonyl",
        "carboxyl": "carboxylic acid",
        "ketone": "ketone",
        "ketone_acetyl": "acetyl group",
        "aldehyde": "aldehyde",
        "hydroxyl": "hydroxyl",
        "amine": "amine",
        "nitro": "nitro group",
        "nitrile": "nitrile",
        "hydroxylamine": "N-hydroxylamine fragment",
        "thiol": "thiol",
        "sulfide": "sulfide linker",
        "sulfoxide": "sulfoxide",
        "sulfone": "sulfone",
        "sulfinyl": "sulfinyl group",
        "thioether": "thioether linker",
        "F": "fluorine",
        "Cl": "chlorine",
        "Br": "bromine",
        "I": "iodine",
        "halo": "halogen",
        "benzene_ring": "benzene ring",
    }
    return label.get(name, name)


def smarts_for(name: str) -> str:
    spec = GROUP_REGISTRY.get(name)
    if spec is None:
        return name
    return spec.count_smarts
