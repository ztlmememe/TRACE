"""Regenerate deterministic contracts and compare supervised targets by ID."""

import argparse
import json
import sys
from pathlib import Path
from itertools import islice

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TASKS = ROOT / "scripts/tasks"
MUMO = {"bdp": "bbbp+drd2+plogp", "bdq": "bbbp+drd2+qed", "bpq": "bbbp+plogp+qed"}


def lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def render_tomg(limit):
    sys.path.insert(0, str(TASKS / "site_motif_trace"))
    from build_dataset_v2 import analyze, build_local_diff, render

    for row in islice(lines(DATA / "tomg/train/narrative.jsonl"), limit):
        diff = analyze(row)
        row["completion"], _ = render(row, diff, build_local_diff(row, diff))
        yield row


def render_mumo(task, limit):
    sys.path.insert(0, str(TASKS / "mumo_trace"))
    from build_dataset import _build_one_row
    from build_sftb_aligned import render
    from analyzer import analyze
    from local_diff import build_local_diff

    name = MUMO[task]
    path = DATA / f"mumo/raw/TRAIN_multi_prop/IND_sft_train_data_{name}.json"
    for i, raw in enumerate(islice(json.loads(path.read_text()), limit)):
        row = _build_one_row(raw, i, name)
        pair = dict(
            input_smiles=row["source_smiles"],
            target_smiles=row["target_smiles"],
            task=name,
            target_claim=[],
        )
        diff = analyze(pair)
        row["completion"], row["diff_class"] = render(
            row, diff, build_local_diff(pair, diff)
        )
        yield row


def render_tdc(task, limit):
    sys.path.insert(0, str(TASKS / "tdc_pairmolgen"))
    from spec import TdcPairFacts
    from template_render import render_explanatory_v2

    path = DATA / f"tdc/train/sft_train_{task}.json"
    for row in islice(json.loads(path.read_text()), limit):
        row["completion"], _ = render_explanatory_v2(TdcPairFacts(**row["facts"]))
        yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", choices=["tomg", "mumo", "tdc"])
    p.add_argument("--task")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.benchmark == "tomg":
        rows = render_tomg(a.limit)
        ref = DATA / "tomg/train/trace.jsonl"
    elif a.benchmark == "mumo" and a.task in MUMO:
        rows = render_mumo(a.task, a.limit)
        ref = DATA / f"mumo/train/{a.task}.jsonl"
    elif a.benchmark == "tdc" and a.task in {"drd2", "logp", "qed"}:
        rows = render_tdc(a.task, a.limit)
        ref = DATA / f"tdc/train/trace/{a.task}.jsonl"
    else:
        p.error("Select --task for this benchmark")
    targets = {x["row_id"]: x for x in islice(lines(ref), a.limit)}
    a.output.parent.mkdir(exist_ok=True, parents=True)
    n = 0
    with a.output.open("w") as out:
        for row in rows:
            key = row["row_id"]
            expected = targets.pop(key)
            for field in ("instruction", "prompt", "completion", "target_smiles"):
                if field in expected and row.get(field) != expected[field]:
                    raise ValueError(f"{key}: {field} differs from released data")
            print(json.dumps(row, ensure_ascii=False), file=out)
            n += 1
    if targets or not n:
        raise ValueError("Incomplete regeneration")
    print(f"Matched {n} supervised examples")


if __name__ == "__main__":
    main()
