import os

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from admet_ai import ADMETModel
from rdkit import Chem
from rdkit import rdBase

from proper_utils import qed, penalized_logp

rdBase.DisableLog("rdApp.*")

model = ADMETModel()

app = FastAPI(title="ADMET Prediction API (batched)")


class SmilesInput(BaseModel):
    smiles: str


class SmilesBatchInput(BaseModel):
    smiles: list[str]


def _fallback_prediction():
    return {"mutagenicity": 0.0, "bbbp": 0.0, "qed": 0.0, "plogp": 0.0}


def predict_smiles(smiles: str):
    if not smiles or Chem.MolFromSmiles(smiles) is None:
        return _fallback_prediction()
    try:
        preds = model.predict(smiles=smiles)
        mutagenicity = preds["AMES"]
        bbbp = preds["BBB_Martins"]
        qed_score = qed(smiles)
        plogp = penalized_logp(smiles)
        return {
            "mutagenicity": mutagenicity,
            "bbbp": bbbp,
            "qed": qed_score,
            "plogp": plogp,
        }
    except Exception as exc:
        print(f"[WARN] ADMET prediction failed for {smiles!r}: {exc}", flush=True)
        return _fallback_prediction()


def predict_smiles_batch(smiles_list):
    n = len(smiles_list)
    results = [None] * n
    valid_pos = []
    valid_smiles = []
    for i, s in enumerate(smiles_list):
        if not s or Chem.MolFromSmiles(s) is None:
            results[i] = _fallback_prediction()
        else:
            valid_pos.append(i)
            valid_smiles.append(s)

    if valid_smiles:
        uniq = list(dict.fromkeys(valid_smiles))
        ames_by_smiles = None
        bbb_by_smiles = None
        try:
            df = model.predict(smiles=uniq)
            ames_col = df["AMES"].tolist()
            bbb_col = df["BBB_Martins"].tolist()
            ames_by_smiles = {s: ames_col[k] for k, s in enumerate(uniq)}
            bbb_by_smiles = {s: bbb_col[k] for k, s in enumerate(uniq)}
        except Exception as exc:
            print(
                f"[WARN] ADMET batch predict failed ({len(uniq)} smiles): {exc}",
                flush=True,
            )

        for j, i in enumerate(valid_pos):
            s = valid_smiles[j]
            if ames_by_smiles is None or s not in ames_by_smiles:
                results[i] = predict_smiles(s)
                continue
            try:
                results[i] = {
                    "mutagenicity": ames_by_smiles[s],
                    "bbbp": bbb_by_smiles[s],
                    "qed": qed(s),
                    "plogp": penalized_logp(s),
                }
            except Exception as exc:
                print(
                    f"[WARN] ADMET batch post-process failed for {s!r}: {exc}",
                    flush=True,
                )
                results[i] = predict_smiles(s)
    return results


@app.post("/predict/")
async def predict_post(smiles_input: SmilesInput):
    return predict_smiles(smiles_input.smiles)


@app.get("/predict/")
async def predict_get(smiles: str):
    return predict_smiles(smiles)


@app.post("/predict_batch/")
async def predict_batch_post(batch: SmilesBatchInput):
    return {"results": predict_smiles_batch(batch.smiles)}


if __name__ == "__main__":
    port = int(os.environ.get("ADMET_PORT", "10086"))
    uvicorn.run(app, host="127.0.0.1", port=port)
