from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .translator import (
    GROUP_ATTACH_SMILES,
    GROUP_QUERY_SMARTS,
    GROUP_SMILES,
    Operation,
    claim_to_operation,
    edit_to_operation,
    normalize_property,
)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, QED, rdFMCS

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    Chem = None
    Crippen = None
    Descriptors = None
    QED = None
    rdFMCS = None


PROP_FN = {
    "MR": lambda mol: Crippen.MolMR(mol),
    "LogP": lambda mol: Crippen.MolLogP(mol),
    "QED": lambda mol: QED.qed(mol),
    "MolWt": lambda mol: Descriptors.MolWt(mol),
    "TPSA": lambda mol: Descriptors.TPSA(mol),
}


@dataclass(frozen=True)
class DiffSignature:
    removed_atoms: Counter
    added_atoms: Counter


def _require_rdkit() -> None:
    if Chem is None:
        raise RuntimeError("RDKit is required for consistency verification")


def mol_from_smiles(smiles: str | None):
    _require_rdkit()
    if not smiles:
        return None
    return Chem.MolFromSmiles(str(smiles), sanitize=True)


def _sanitize_candidate(rw_mol):
    mol = rw_mol.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def execute_op(mol, op: Operation) -> list:
    _require_rdkit()
    if mol is None:
        return []
    if op.op_type == "substitute_atom":
        return _execute_substitute_atom(mol, op.op_args["from"], op.op_args["to"])
    if op.op_type == "add_group":
        return _execute_add_group(mol, op.op_args["group"])
    if op.op_type == "remove_group":
        return _execute_remove_group(mol, op.op_args["group"])
    return []


def _execute_substitute_atom(mol, from_symbol: str, to_symbol: str) -> list:
    try:
        atomic_num = Chem.GetPeriodicTable().GetAtomicNumber(to_symbol)
    except Exception:
        return []
    products = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != from_symbol:
            continue
        rw_mol = Chem.RWMol(mol)
        rw_mol.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(atomic_num)
        candidate = _sanitize_candidate(rw_mol)
        if candidate is not None:
            products.append(candidate)
    return products


def _execute_add_group(mol, group: str) -> list:
    group_mol = Chem.MolFromSmiles(GROUP_ATTACH_SMILES[group], sanitize=True)
    if group_mol is None or group_mol.GetNumAtoms() == 0:
        return []
    products = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 or atom.GetTotalNumHs() <= 0:
            continue
        rw_mol = Chem.RWMol(mol)
        offset = rw_mol.GetNumAtoms()
        for group_atom in group_mol.GetAtoms():
            rw_mol.AddAtom(group_atom)
        for bond in group_mol.GetBonds():
            rw_mol.AddBond(
                offset + bond.GetBeginAtomIdx(),
                offset + bond.GetEndAtomIdx(),
                bond.GetBondType(),
            )
        rw_mol.AddBond(atom.GetIdx(), offset, Chem.BondType.SINGLE)
        candidate = _sanitize_candidate(rw_mol)
        if candidate is not None:
            products.append(candidate)
    return products


def _execute_remove_group(mol, group: str) -> list:
    query = Chem.MolFromSmarts(GROUP_QUERY_SMARTS.get(group, GROUP_SMILES[group]))
    if query is None:
        return []
    products = []
    seen_matches = set()
    for match in mol.GetSubstructMatches(query):
        atom_ids = tuple(sorted(match))
        if atom_ids in seen_matches:
            continue
        seen_matches.add(atom_ids)
        rw_mol = Chem.RWMol(mol)
        for atom_idx in sorted(atom_ids, reverse=True):
            rw_mol.RemoveAtom(atom_idx)
        candidate = _sanitize_candidate(rw_mol)
        if candidate is not None:
            products.append(candidate)
    return products


def _sign(value: float, tol: float = 1e-8) -> int:
    if value > tol:
        return 1
    if value < -tol:
        return -1
    return 0


def verify_layer1(claim: dict[str, str], mol_input) -> str:
    op = claim_to_operation(claim)
    if op is None:
        return "unverifiable"

    prop = normalize_property(claim.get("property"))
    direction = (claim.get("direction") or "").strip().lower()
    if prop is None or direction not in {"increase", "decrease"}:
        return "unverifiable"

    hypo_mols = execute_op(mol_input, op)
    if not hypo_mols:
        return "unverifiable"

    prop_fn = PROP_FN[prop]
    base_value = prop_fn(mol_input)
    directions = [
        _sign(prop_fn(mol) - base_value) for mol in hypo_mols if mol is not None
    ]
    directions = [value for value in directions if value != 0]
    if not directions or len(set(directions)) > 1:
        return "unverifiable"

    actual_dir = directions[0]
    claimed_dir = 1 if direction == "increase" else -1
    return "verified" if actual_dir == claimed_dir else "refuted"


def compute_diff(mol_input, mol_output) -> DiffSignature | None:
    _require_rdkit()
    if mol_input is None or mol_output is None:
        return None
    if mol_input.GetNumAtoms() == 0 or mol_output.GetNumAtoms() == 0:
        return DiffSignature(
            _atom_counter(mol_input.GetAtoms()), _atom_counter(mol_output.GetAtoms())
        )

    result = rdFMCS.FindMCS(
        [mol_input, mol_output], completeRingsOnly=True, ringMatchesRingOnly=True
    )
    if result.canceled or not result.smartsString:
        return DiffSignature(
            _atom_counter(mol_input.GetAtoms()), _atom_counter(mol_output.GetAtoms())
        )

    query = Chem.MolFromSmarts(result.smartsString)
    input_match = set(mol_input.GetSubstructMatch(query))
    output_match = set(mol_output.GetSubstructMatch(query))
    removed = [
        atom for atom in mol_input.GetAtoms() if atom.GetIdx() not in input_match
    ]
    added = [
        atom for atom in mol_output.GetAtoms() if atom.GetIdx() not in output_match
    ]
    return DiffSignature(_atom_counter(removed), _atom_counter(added))


def _atom_counter(atoms) -> Counter:
    return Counter(atom.GetSymbol() for atom in atoms)


def op_to_diff_signature(op: Operation) -> DiffSignature | None:
    if op.op_type == "substitute_atom":
        return DiffSignature(
            Counter({op.op_args["from"]: 1}), Counter({op.op_args["to"]: 1})
        )
    if op.op_type == "add_group":
        group_mol = Chem.MolFromSmiles(
            GROUP_ATTACH_SMILES[op.op_args["group"]], sanitize=True
        )
        if group_mol is None:
            return None
        return DiffSignature(Counter(), _atom_counter(group_mol.GetAtoms()))
    if op.op_type == "remove_group":
        group_mol = Chem.MolFromSmiles(GROUP_SMILES[op.op_args["group"]], sanitize=True)
        if group_mol is None:
            return None
        return DiffSignature(_atom_counter(group_mol.GetAtoms()), Counter())
    return None


def verify_layer3(edit: dict[str, str], mol_input, mol_output) -> str:
    op = edit_to_operation(edit)
    if op is None:
        return "unverifiable"

    actual_diff = compute_diff(mol_input, mol_output)
    expected_diff = op_to_diff_signature(op)
    if actual_diff is None or expected_diff is None:
        return "unverifiable"
    return "verified" if actual_diff == expected_diff else "refuted"
