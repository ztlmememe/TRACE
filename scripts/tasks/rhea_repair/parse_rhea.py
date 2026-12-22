import json
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

DATA = "data/rhea/raw"
RXN_SMILES = f"{DATA}/rhea-reaction-smiles.tsv"
DIRECTIONS = f"{DATA}/rhea-directions.tsv"
CHEBI_SMILES = f"{DATA}/rhea-chebi-smiles.tsv"
CHEBI_NAME = f"{DATA}/chebiId_name.tsv"


def load_directions_canonical():
    keep = set()
    with open(DIRECTIONS) as fh:
        header = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            lr = parts[1].strip()
            if lr:
                keep.add(lr)
    return keep


def element_counts_and_charge(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            return None
    molH = Chem.AddHs(mol)
    cnt = Counter()
    charge = 0
    for a in molH.GetAtoms():
        cnt[a.GetSymbol()] += 1
        charge += a.GetFormalCharge()
    return cnt, charge


def parse_reaction(smiles):
    if ">>" not in smiles:
        return None
    left, right = smiles.split(">>")

    def side(s):
        comps = [c for c in s.split(".") if c]
        canon = []
        for c in comps:
            ec = element_counts_and_charge(c)
            if ec is None:
                return None
            m = Chem.MolFromSmiles(c)
            cs = Chem.MolToSmiles(m)
            canon.append((cs, ec[0], ec[1]))
        grouped = {}
        order = []
        for cs, formula, charge in canon:
            if cs not in grouped:
                grouped[cs] = {
                    "smi": cs,
                    "formula": formula,
                    "charge": charge,
                    "coeff": 0,
                }
                order.append(cs)
            grouped[cs]["coeff"] += 1
        return [grouped[k] for k in order]

    L = side(left)
    R = side(right)
    if L is None or R is None:
        return None
    return L, R


def side_totals(side):
    el = Counter()
    ch = 0
    for comp in side:
        for e, n in comp["formula"].items():
            el[e] += n * comp["coeff"]
        ch += comp["charge"] * comp["coeff"]
    return el, ch


def is_balanced(L, R):
    lel, lch = side_totals(L)
    rel, rch = side_totals(R)
    return lel == rel and lch == rch


def main():
    canonical = load_directions_canonical()
    total = 0
    kept = 0
    rej_generic_or_parse = 0
    rej_unbalanced = 0
    not_canonical = 0
    out = open(f"{DATA}/usable.jsonl", "w")

    n_components_hist = Counter()
    distinct_participants = set()

    with open(RXN_SMILES) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            rid, smiles = parts[0].strip(), parts[1].strip()
            total += 1
            if rid not in canonical:
                not_canonical += 1
                continue
            parsed = parse_reaction(smiles)
            if parsed is None:
                rej_generic_or_parse += 1
                continue
            L, R = parsed
            if not is_balanced(L, R):
                rej_unbalanced += 1
                continue
            kept += 1
            ncomp = sum(c["coeff"] for c in L) + sum(c["coeff"] for c in R)
            n_components_hist[ncomp] += 1
            for c in L + R:
                distinct_participants.add(c["smi"])
            rec = {
                "rhea_id": rid,
                "reactants": [
                    {
                        "smi": c["smi"],
                        "formula": dict(c["formula"]),
                        "charge": c["charge"],
                        "coeff": c["coeff"],
                    }
                    for c in L
                ],
                "products": [
                    {
                        "smi": c["smi"],
                        "formula": dict(c["formula"]),
                        "charge": c["charge"],
                        "coeff": c["coeff"],
                    }
                    for c in R
                ],
            }
            out.write(json.dumps(rec) + "\n")
    out.close()

    summary = {
        "rhea_release": "141 (2026-06-10)",
        "total_directional_lines": total,
        "canonical_LR_considered": total - not_canonical,
        "usable_balanced": kept,
        "rejected_generic_or_parse": rej_generic_or_parse,
        "rejected_unbalanced_as_given": rej_unbalanced,
        "distinct_participant_species": len(distinct_participants),
        "n_components_hist_top": dict(sorted(n_components_hist.items())[:15]),
    }
    with open(f"{DATA}/usable_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
