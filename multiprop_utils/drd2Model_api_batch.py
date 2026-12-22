import pickle
import sys
import os

from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import uvicorn
from rdkit import Chem, rdBase

from proper_utils import fingerprints_from_mol

rdBase.DisableLog("rdApp.*")

drd2_model_name = "./multiprop_utils/clf_py36.pkl"
import sklearn.svm._classes as _sk_svm_classes

sys.modules.setdefault("sklearn.svm.classes", _sk_svm_classes)
drd2_model = pickle.load(open(drd2_model_name, "rb"))

if hasattr(drd2_model, "__dict__"):
    _d = drd2_model.__dict__
    if ("_n_support" not in _d) and ("n_support_" in _d):
        _d["_n_support"] = _d["n_support_"]
        del _d["n_support_"]
    if ("_probA" not in _d) and ("probA_" in _d):
        _d["_probA"] = _d["probA_"]
        del _d["probA_"]
    if ("_probB" not in _d) and ("probB_" in _d):
        _d["_probB"] = _d["probB_"]
        del _d["probB_"]
    if ("n_features_in_" not in _d) and ("support_vectors_" in _d):
        _d["n_features_in_"] = int(_d["support_vectors_"].shape[1])

app = FastAPI(title="DRD2 Prediction API (batched)")


class SmilesInput(BaseModel):
    smiles: str


class SmilesBatchInput(BaseModel):
    smiles: list[str]


def get_drd2_score(s):
    if s is None:
        return 0.0
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return 0.0
    try:
        fp = fingerprints_from_mol(mol)
        score = drd2_model.predict_proba(fp)[:, 1]
        return float(score)
    except Exception as exc:
        print(f"[WARN] DRD2 prediction failed for {s!r}: {exc}", flush=True)
        return 0.0


def get_drd2_score_batch(smiles_list):
    n = len(smiles_list)
    results = [None] * n
    valid_pos = []
    valid_smiles = []
    for i, s in enumerate(smiles_list):
        if s is None or Chem.MolFromSmiles(s) is None:
            results[i] = 0.0
        else:
            valid_pos.append(i)
            valid_smiles.append(s)

    if valid_smiles:
        uniq = list(dict.fromkeys(valid_smiles))
        score_by_smiles = None
        try:
            fps = [fingerprints_from_mol(Chem.MolFromSmiles(s)) for s in uniq]
            mat = np.vstack(fps)
            scores = drd2_model.predict_proba(mat)[:, 1]
            score_by_smiles = {s: float(scores[k]) for k, s in enumerate(uniq)}
        except Exception as exc:
            print(
                f"[WARN] DRD2 batch predict failed ({len(uniq)} smiles): {exc}",
                flush=True,
            )

        for j, i in enumerate(valid_pos):
            s = valid_smiles[j]
            if score_by_smiles is None or s not in score_by_smiles:
                results[i] = get_drd2_score(s)
            else:
                results[i] = score_by_smiles[s]
    return results


@app.post("/predict/")
async def predict_post(smiles_input: SmilesInput):
    return {"drd2": get_drd2_score(smiles_input.smiles)}


@app.get("/predict/")
async def predict_get(smiles: str):
    return {"drd2": get_drd2_score(smiles)}


@app.post("/predict_batch/")
async def predict_batch_post(batch: SmilesBatchInput):
    scores = get_drd2_score_batch(batch.smiles)
    return {"results": [{"drd2": x} for x in scores]}


if __name__ == "__main__":
    port = int(os.environ.get("DRD2_PORT", "10087"))
    uvicorn.run(app, host="127.0.0.1", port=port)
