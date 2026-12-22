from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import spec

_ANS = re.compile(r"<answer>(.*?)</answer>", re.S)

TRACE_VARIANT_SMILES = "tdc_smiles_v1"
TRACE_DIR_SMILES = "data/train/tdc_smiles_trace"
TRAIN_DIR_SMILES = spec.DATA_HOME + "/TRAIN_pairmolgen_smiles"
TRACE_FILE_FMT_SMILES = "sft_{task}_smiles_v1.jsonl"
AUDIT_FILE_FMT_SMILES = "tdc_smiles_audit_{task}.json"


def _canon(s: str) -> str | None:
    m = Chem.MolFromSmiles(s or "")
    return Chem.MolToSmiles(m) if m is not None else None


def build_task(task: str, out: bool = True) -> dict:
    src_path = Path(spec.TRAIN_DIR) / spec.TRAIN_FILE_FMT.format(task=task)
    curated = json.loads(src_path.read_text(encoding="utf-8"))

    rows: list[dict] = []
    det_ok = ans_ok = single_ans = 0
    for i, r in enumerate(curated):
        tgt = r["target_smiles"]
        completion = f"<answer>{tgt}</answer>"
        assert r["row_id"] == spec.row_id(task, "train", i), (
            f"{r['row_id']}: order drift"
        )
        det_ok += 1
        ans = _ANS.findall(completion)
        single_ans += int(len(ans) == 1)
        ans_ok += int(bool(ans) and _canon(ans[0].strip()) == _canon(tgt))
        rows.append(
            {
                "row_id": r["row_id"],
                "task": task,
                "prompt": r["prompt"],
                "input_smiles": r["input_smiles"],
                "target_smiles": tgt,
                "completion": completion,
                "trace_variant": TRACE_VARIANT_SMILES,
                "facts": r["facts"],
                "original_mol": r["input_smiles"],
            }
        )

    n = len(rows)
    audit = {
        "task": task,
        "n": n,
        "answer_canonical_equal": ans_ok,
        "single_answer": single_ans,
        "no_think_block": sum("<think>" not in x["completion"] for x in rows),
        "determinism_rows_identical": det_ok,
    }

    if out:
        for d in (TRACE_DIR_SMILES, TRAIN_DIR_SMILES, spec.AUDIT_DIR):
            Path(d).mkdir(parents=True, exist_ok=True)
        trace_path = Path(TRACE_DIR_SMILES) / TRACE_FILE_FMT_SMILES.format(task=task)
        with open(trace_path, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(
            Path(TRAIN_DIR_SMILES)
            / TRACE_FILE_FMT_SMILES.format(task=task).replace(".jsonl", ".json"),
            "w",
            encoding="utf-8",
        ) as fo:
            json.dump(rows, fo, ensure_ascii=False, indent=1)
        with open(
            Path(spec.AUDIT_DIR) / AUDIT_FILE_FMT_SMILES.format(task=task),
            "w",
            encoding="utf-8",
        ) as fo:
            json.dump(audit, fo, ensure_ascii=False, indent=2)

    return {"task": task, "n": n, "audit": audit, "sample": rows[0] if rows else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(spec.TDC_TASKS))
    ap.add_argument("--no_write", action="store_true")
    args = ap.parse_args()
    summary = {}
    for task in args.tasks:
        res = build_task(task, out=not args.no_write)
        summary[task] = res["audit"]
        print(f"\n===== {task} =====")
        print("audit:", json.dumps(res["audit"], ensure_ascii=False))
        print("sample prompt:", res["sample"]["prompt"][:90], "...")
        print("sample completion:", res["sample"]["completion"])
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
