from __future__ import annotations

from .aggregator import aggregate
from .parser import parse_extractor_output
from .verifier import mol_from_smiles, verify_layer1, verify_layer3


def compute_consistency_from_items(
    items: dict[str, list[dict[str, str]]],
    mol_input_smiles: str,
    mol_output_smiles: str | None,
) -> dict[str, object]:
    mol_input = mol_from_smiles(mol_input_smiles)
    mol_output = mol_from_smiles(mol_output_smiles) if mol_output_smiles else None
    if mol_input is None:
        return {
            "r_consistency": 0.0,
            "layer1_results": [],
            "layer3_results": [],
            "valid": False,
        }

    layer1_results = [
        verify_layer1(claim, mol_input) for claim in items.get("claims", [])
    ]
    layer3_results = []
    if mol_output is not None:
        layer3_results = [
            verify_layer3(edit, mol_input, mol_output)
            for edit in items.get("edits", [])
        ]
    else:
        layer3_results = ["unverifiable" for _ in items.get("edits", [])]

    return {
        "r_consistency": aggregate(layer1_results, layer3_results),
        "layer1_results": layer1_results,
        "layer3_results": layer3_results,
        "valid": True,
    }


def compute_consistency(
    extractor_output: str,
    mol_input_smiles: str,
    mol_output_smiles: str | None,
    output_format: str = "xml",
) -> float:
    try:
        items = parse_extractor_output(extractor_output, output_format=output_format)
        result = compute_consistency_from_items(
            items, mol_input_smiles, mol_output_smiles
        )
        return float(result["r_consistency"])
    except Exception:
        return 0.0
