from __future__ import annotations

import math
import os
import pickle

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

try:
    from spec import ORACLE_DIR as _DEFAULT_ORACLE_DIR
except Exception:
    _DEFAULT_ORACLE_DIR = "data/tdc/raw/oracle"
ORACLE_DIR = os.environ.get("TDC_ORACLE_DIR", _DEFAULT_ORACLE_DIR)

_drd2_model = None
_fscores = None

_VALID = ("drd2", "qed", "logp")


def _load_drd2():
    global _drd2_model
    if _drd2_model is None:
        with open(os.path.join(ORACLE_DIR, "drd2_current.pkl"), "rb") as f:
            _drd2_model = pickle.load(f)
    return _drd2_model


def _fp_drd2(mol):
    fp = AllChem.GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)
    nfp = np.zeros((1, 2048), np.int32)
    for idx, v in fp.GetNonzeroElements().items():
        nfp[0, idx % 2048] += int(v)
    return nfp


def drd2(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return 0.0
    return float(_load_drd2().predict_proba(_fp_drd2(mol))[0, 1])


def _read_fscores():
    global _fscores
    if _fscores is not None:
        return
    with open(os.path.join(ORACLE_DIR, "fpscores.pkl"), "rb") as f:
        raw = pickle.load(f)
    d = {}
    for i in raw:
        for j in range(1, len(i)):
            d[i[j]] = float(i[0])
    _fscores = d


def _sa_score(m):
    _read_fscores()
    fp = rdMolDescriptors.GetMorganFingerprint(m, 2)
    fps = fp.GetNonzeroElements()
    score1 = 0.0
    nf = 0
    for bitId, v in fps.items():
        nf += v
        score1 += _fscores.get(bitId, -4) * v
    score1 /= nf

    nAtoms = m.GetNumAtoms()
    nChiralCenters = len(Chem.FindMolChiralCenters(m, includeUnassigned=True))
    ri = m.GetRingInfo()
    nBridgeheads = rdMolDescriptors.CalcNumBridgeheadAtoms(m)
    nSpiro = rdMolDescriptors.CalcNumSpiroAtoms(m)
    nMacrocycles = sum(1 for x in ri.AtomRings() if len(x) > 8)

    sizePenalty = nAtoms**1.005 - nAtoms
    stereoPenalty = math.log10(nChiralCenters + 1)
    spiroPenalty = math.log10(nSpiro + 1)
    bridgePenalty = math.log10(nBridgeheads + 1)
    macrocyclePenalty = math.log10(2) if nMacrocycles > 0 else 0.0

    score2 = (
        0.0
        - sizePenalty
        - stereoPenalty
        - spiroPenalty
        - bridgePenalty
        - macrocyclePenalty
    )

    score3 = 0.0
    if nAtoms > len(fps):
        score3 = math.log(float(nAtoms) / len(fps)) * 0.5

    sascore = score1 + score2 + score3
    mn, mx = -4.0, 2.5
    sascore = 11.0 - (sascore - mn + 1) / (mx - mn) * 9.0
    if sascore > 8.0:
        sascore = 8.0 + math.log(sascore + 1.0 - 9.0)
    if sascore > 10.0:
        sascore = 10.0
    elif sascore < 1.0:
        sascore = 1.0
    return sascore


def penalized_logp(smiles: str) -> float:
    import networkx as nx

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return -100.0
    logP_mean, logP_std = 2.4570953396190123, 1.434324401111988
    SA_mean, SA_std = -3.0525811293166134, 0.8335207024513095
    cycle_mean, cycle_std = -0.0485696876403053, 0.2860212110245455
    log_p = Descriptors.MolLogP(mol)
    SA = -_sa_score(mol)
    cycle_list = nx.cycle_basis(nx.Graph(Chem.rdmolops.GetAdjacencyMatrix(mol)))
    cycle_length = 0 if len(cycle_list) == 0 else max(len(j) for j in cycle_list)
    cycle_length = 0 if cycle_length <= 6 else cycle_length - 6
    cycle_score = -cycle_length
    return (
        ((log_p - logP_mean) / logP_std)
        + ((SA - SA_mean) / SA_std)
        + ((cycle_score - cycle_mean) / cycle_std)
    )


def qed(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return float(QED.qed(mol)) if mol is not None else 0.0


def oracle_value(task: str, smiles: str) -> float:
    t = str(task or "").lower()
    if t == "drd2":
        return drd2(smiles)
    if t == "logp":
        return penalized_logp(smiles)
    if t == "qed":
        return qed(smiles)
    raise ValueError(f"unknown task {task!r}; expected one of {_VALID}")


if __name__ == "__main__":
    src = "COC(=O)CCC(=O)N[C@@H]1CCCc2ccccc21"
    tgt = "O=C(CN1CCN(c2ccc(O)cc2)CC1)NC1CCCc2ccccc21"
    ref = {"drd2": (0.0019, 0.7767), "logp": (0.7810, 1.0367), "qed": (0.8447, 0.8748)}
    ok = True
    for t in _VALID:
        a, b = round(oracle_value(t, src), 4), round(oracle_value(t, tgt), 4)
        ra, rb = ref[t]
        match = abs(a - ra) < 1e-3 and abs(b - rb) < 1e-3
        ok = ok and match
        print(
            f"{t:5s} src={a} (ref {ra})  tgt={b} (ref {rb})  {'OK' if match else 'MISMATCH'}"
        )
    print("ORACLE_LOCAL_VALIDATED" if ok else "ORACLE_LOCAL_MISMATCH")
