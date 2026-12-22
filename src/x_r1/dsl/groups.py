from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem


@dataclass(frozen=True)
class GroupSpec:
    canonical: str
    aliases: tuple[str, ...]
    count_smarts: str
    edit_smarts: Optional[tuple[str, ...]]
    attach_smiles: Optional[str]
    is_class: bool = False
    members: tuple[str, ...] = ()
    removable_external_bond_count: tuple[int, ...] = (1,)
    pick_largest_fragment_after_removal: bool = False
    removable_match_atoms_to_delete: Optional[tuple[int, ...]] = None
    aromatic_substituent_reconnect: bool = False
    linker_cleave_reconnect: bool = False

    @property
    def addable(self) -> bool:
        return self.attach_smiles is not None

    @property
    def removable(self) -> bool:
        return self.edit_smarts is not None


def _spec(
    canonical: str,
    aliases,
    count_smarts: str,
    edit_smarts,
    attach_smiles: Optional[str],
    *,
    is_class: bool = False,
    members=(),
    removable_external_bond_count: tuple[int, ...] = (1,),
    pick_largest_fragment_after_removal: bool = False,
    removable_match_atoms_to_delete: Optional[tuple[int, ...]] = None,
    aromatic_substituent_reconnect: bool = False,
    linker_cleave_reconnect: bool = False,
) -> GroupSpec:
    return GroupSpec(
        canonical=canonical,
        aliases=tuple(aliases),
        count_smarts=count_smarts,
        edit_smarts=tuple(edit_smarts) if edit_smarts is not None else None,
        attach_smiles=attach_smiles,
        is_class=is_class,
        members=tuple(members),
        removable_external_bond_count=tuple(removable_external_bond_count),
        pick_largest_fragment_after_removal=pick_largest_fragment_after_removal,
        removable_match_atoms_to_delete=(
            tuple(removable_match_atoms_to_delete)
            if removable_match_atoms_to_delete is not None
            else None
        ),
        aromatic_substituent_reconnect=aromatic_substituent_reconnect,
        linker_cleave_reconnect=linker_cleave_reconnect,
    )


GROUP_REGISTRY: dict[str, GroupSpec] = {
    "hydroxyl": _spec(
        "hydroxyl",
        ["OH", "hydroxy", "hydroxyl group", "-OH"],
        "[OX2H]",
        ["[OX2H]"],
        "[*]O",
    ),
    "aldehyde": _spec(
        "aldehyde",
        ["-CHO", "CHO", "formyl"],
        "[CX3H1](=O)[#6]",
        ["[CX3H1]=[OX1]"],
        "[*]C=O",
    ),
    "aldehyde_ch2cho": _spec(
        "aldehyde_ch2cho",
        ["acetaldehyde_fragment", "-CH2CHO", "ch2cho"],
        "[CX3H1](=O)[#6]",
        ["[CX4H2][CX3H1]=[OX1]"],
        "[*]CC=O",
    ),
    "hydroxylamine": _spec(
        "hydroxylamine",
        ["n-hydroxylamine", "nhoh"],
        "[NX3;!$(N=*)][OX2H1]",
        ["[NX3;!$(N=*)][OX2H1]"],
        "[*]NO",
    ),
    "ketone_acetyl": _spec(
        "ketone_acetyl",
        ["acetyl", "methyl_ketone"],
        "[#6][CX3](=O)[CX4H3]",
        ["[CX3](=O)[CX4H3]"],
        "[*]C(C)=O",
    ),
    "sulfinyl": _spec(
        "sulfinyl",
        ["sulfoxide_sh"],
        "[SX3H]=O",
        ["[SX3H]=O"],
        "[*]S=O",
    ),
    "ketone": _spec(
        "ketone",
        ["oxo"],
        "[#6][CX3](=O)[#6]",
        None,
        None,
    ),
    "carboxyl": _spec(
        "carboxyl",
        ["COOH", "carboxylic acid", "carboxylic-acid", "-COOH"],
        "[CX3](=O)[OX2H1]",
        ["[CX3](=O)[OX2H1]"],
        "[*]C(=O)O",
    ),
    "ester": _spec(
        "ester",
        [],
        "[#6][CX3](=O)[OX2H0][#6]",
        None,
        None,
    ),
    "amide": _spec(
        "amide",
        [],
        "[NX3][CX3](=[OX1])[#6]",
        ["[CX3](=[OX1])[NX3]"],
        None,
        removable_external_bond_count=(1, 2),
        pick_largest_fragment_after_removal=True,
        removable_match_atoms_to_delete=(0, 1),
    ),
    "amine": _spec(
        "amine",
        ["NH2", "primary amine", "amino"],
        "[NX3;H2,H1;!$(NC=O)]",
        ["[NX3;H2,H1;!$(NC=O)]"],
        "[*]N",
        removable_external_bond_count=(1, 2),
        linker_cleave_reconnect=True,
    ),
    "nitro": _spec(
        "nitro",
        ["NO2", "nitro group"],
        "[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]",
        ["[NX3](=O)=O", "[NX3+](=O)[O-]"],
        "[*][N+](=O)[O-]",
    ),
    "halo": _spec(
        "halo",
        ["halogen", "halide"],
        "[F,Cl,Br,I]",
        ["[F]", "[Cl]", "[Br]", "[I]"],
        None,
        is_class=True,
        members=["F", "Cl", "Br", "I"],
    ),
    "F": _spec("F", ["fluoro", "fluorine", "fluoride"], "[F]", ["[F]"], "[*]F"),
    "Cl": _spec("Cl", ["chloro", "chlorine", "chloride"], "[Cl]", ["[Cl]"], "[*]Cl"),
    "Br": _spec("Br", ["bromo", "bromine", "bromide"], "[Br]", ["[Br]"], "[*]Br"),
    "I": _spec("I", ["iodo", "iodine", "iodide"], "[I]", ["[I]"], "[*]I"),
    "nitrile": _spec(
        "nitrile",
        ["cyano", "CN", "-CN", "cyanide"],
        "[NX1]#[CX2]",
        ["[NX1]#[CX2]"],
        "[*]C#N",
    ),
    "thiol": _spec(
        "thiol",
        ["SH", "mercapto", "sulfhydryl", "-SH"],
        "[#16X2H]",
        ["[#16X2H]"],
        "[*]S",
    ),
    "sulfide": _spec(
        "sulfide",
        [],
        "[#16X2H0]",
        None,
        None,
    ),
    "disulfide": _spec(
        "disulfide",
        ["SS"],
        "[#16X2H0][#16X2H0]",
        None,
        None,
    ),
    "sulfoxide": _spec(
        "sulfoxide",
        ["SO"],
        "[$([#16X3]=[OX1]),$([#16X3+][OX1-])]",
        None,
        None,
    ),
    "sulfone": _spec(
        "sulfone",
        ["SO2"],
        "[$([#16X4](=[OX1])=[OX1]),$([#16X4+2]([OX1-])[OX1-])]",
        None,
        None,
    ),
    "borane": _spec(
        "borane",
        [],
        "[BX3]",
        None,
        None,
    ),
    "benzene_ring": _spec(
        "benzene_ring",
        ["benzene", "benzene ring", "benzene rings", "phenyl"],
        "[cR1]1[cR1][cR1][cR1][cR1][cR1]1",
        ["[cR1]1[cR1][cR1][cR1][cR1][cR1]1"],
        "[*]c1ccccc1",
        removable_external_bond_count=(1, 2, 3, 4),
        aromatic_substituent_reconnect=True,
    ),
    "anhydride": _spec(
        "anhydride",
        [],
        "[CX3](=[OX1])[OX2][CX3](=[OX1])",
        None,
        None,
    ),
    "thioether": _spec(
        "thioether",
        [],
        "[SX2][CX4]",
        None,
        None,
    ),
}


def _build_alias_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for canonical, spec in GROUP_REGISTRY.items():
        keys = [canonical, *spec.aliases]
        for k in keys:
            norm = k.strip().lower()
            if not norm:
                continue
            existing = idx.get(norm)
            if existing is not None and existing != canonical:
                raise ValueError(
                    f"Alias collision: {norm!r} maps to both {existing!r} and {canonical!r}"
                )
            idx[norm] = canonical
    return idx


ALIAS_INDEX: dict[str, str] = _build_alias_index()


def canonical_key(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    return ALIAS_INDEX.get(text.strip().lower())


def _validate_smarts(label: str, smarts: str) -> None:
    if Chem.MolFromSmarts(smarts) is None:
        raise ValueError(f"{label} SMARTS does not parse: {smarts!r}")


def _validate_attach_smiles(spec: GroupSpec) -> None:
    if spec.attach_smiles is None:
        return
    frag = Chem.MolFromSmiles(spec.attach_smiles)
    if frag is None:
        raise ValueError(
            f"GROUP_REGISTRY[{spec.canonical!r}].attach_smiles {spec.attach_smiles!r} fails MolFromSmiles"
        )
    dummies = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        raise ValueError(
            f"GROUP_REGISTRY[{spec.canonical!r}].attach_smiles must contain exactly one [*] dummy; got {len(dummies)}"
        )
    dummy = dummies[0]
    if dummy.GetDegree() != 1:
        raise ValueError(
            f"GROUP_REGISTRY[{spec.canonical!r}].attach_smiles dummy must have degree 1; got {dummy.GetDegree()}"
        )
    bond = dummy.GetBonds()[0]
    if bond.GetBondType() != Chem.BondType.SINGLE:
        raise ValueError(
            f"GROUP_REGISTRY[{spec.canonical!r}].attach_smiles dummy-neighbor bond must be SINGLE; got {bond.GetBondType()}"
        )


def _validate_registry() -> None:
    for key, spec in GROUP_REGISTRY.items():
        if key != spec.canonical:
            raise ValueError(
                f"Registry key {key!r} != spec.canonical {spec.canonical!r}"
            )
        _validate_smarts(f"GROUP_REGISTRY[{key!r}].count_smarts", spec.count_smarts)
        if spec.edit_smarts is not None:
            for i, sm in enumerate(spec.edit_smarts):
                _validate_smarts(f"GROUP_REGISTRY[{key!r}].edit_smarts[{i}]", sm)
        _validate_attach_smiles(spec)
        if spec.is_class:
            if not spec.members:
                raise ValueError(f"Class group {key!r} has empty members")
            for member in spec.members:
                if member not in GROUP_REGISTRY:
                    raise ValueError(f"Class {key!r} member {member!r} not in registry")


_validate_registry()


def count_group(mol, group_key: str) -> int:
    if mol is None:
        return 0
    spec = GROUP_REGISTRY.get(group_key)
    if spec is None:
        raise KeyError(f"unknown group {group_key!r}")
    query = Chem.MolFromSmarts(spec.count_smarts)
    matches = mol.GetSubstructMatches(query)
    n = len(matches)
    if group_key == "sulfide":
        ex = Chem.MolFromSmarts(GROUP_REGISTRY["disulfide"].count_smarts)
        n -= len(mol.GetSubstructMatches(ex))
    return n
