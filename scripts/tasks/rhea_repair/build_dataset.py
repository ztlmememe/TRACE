from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
_SRC = _REPO / "src" / "x_r1"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rhea_repair_utils import (
    S_RHEA_ANSWER_V1,
    S_RHEA_TRACE_V1,
    cmax_for,
    corrupt,
    encode_state,
    is_balanced,
    min_edit_depth,
    process_scores,
    render_answer_completion,
    render_prompt,
    render_trace_completion,
    score_rhea_answer,
    state_from_usable,
    teacher_edits,
)

DEFAULT_USABLE = "data/rhea/raw/usable.jsonl"
DATA_VERSION = "rhea"
DEFAULT_OUTPUT_ROOT = f"build/rhea"


def _load_usable(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_instance(
    rec: dict[str, Any], rng: random.Random, args
) -> dict[str, Any] | None:
    state = state_from_usable(rec)
    species = state["species"]
    gold = state["gold"]
    if len(gold) < 2:
        return None
    if len(gold) > args.max_species:
        return None
    cmax = cmax_for(gold)
    c_corr = corrupt(gold, rng, args.n_ops, cmax)
    if c_corr is None:
        return None
    if is_balanced(species, c_corr):
        return None
    depth = min_edit_depth(species, c_corr, cmax, cap=args.depth_cap)
    if depth is None or depth < args.min_depth:
        return None
    if len(render_prompt(species, c_corr)) > args.max_prompt_chars:
        return None
    return {
        "rhea_id": rec.get("rhea_id"),
        "species": species,
        "gold": gold,
        "corrupt": c_corr,
        "n_species": len(gold),
        "edit_depth": depth,
        "n_ops": args.n_ops,
        "cmax": cmax,
    }


def _materialize(
    inst: dict[str, Any], arm: str, split: str, idx: int
) -> dict[str, Any]:
    species = inst["species"]
    c_corr = inst["corrupt"]
    gold = inst["gold"]
    edits = teacher_edits(c_corr, gold)
    if arm == "answer":
        system = S_RHEA_ANSWER_V1
        completion = render_answer_completion(edits)
    else:
        system = S_RHEA_TRACE_V1
        completion = render_trace_completion(species, c_corr, gold)
    return {
        "row_id": f"rhea_{split}_{idx:04d}",
        "split": split,
        "arm": arm,
        "rhea_id": inst["rhea_id"],
        "n_species": inst["n_species"],
        "edit_depth": inst["edit_depth"],
        "n_ops": inst["n_ops"],
        "prompt": render_prompt(species, c_corr),
        "system": system,
        "completion": completion,
        "rhea_state": encode_state(species, c_corr),
        "solution": render_answer_completion(edits),
        "species": species,
        "corrupt": c_corr,
        "gold": gold,
    }


def _eval_row(inst: dict[str, Any], split: str, idx: int) -> dict[str, Any]:
    species = inst["species"]
    c_corr = inst["corrupt"]
    return {
        "row_id": f"rhea_{split}_{idx:04d}",
        "split": split,
        "rhea_id": inst["rhea_id"],
        "n_species": inst["n_species"],
        "edit_depth": inst["edit_depth"],
        "prompt": render_prompt(species, c_corr),
        "rhea_state": encode_state(species, c_corr),
        "species": species,
        "corrupt": c_corr,
        "gold": inst["gold"],
    }


def _audit_rows(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    failures = []
    for row in rows:
        species = row["species"]
        c_corr = row["corrupt"]
        res = score_rhea_answer(row["completion"], species, c_corr)
        if res["success"] != 1.0:
            failures.append(
                {
                    "row_id": row["row_id"],
                    "kind": f"teacher_not_success:{res['reason']}",
                }
            )
        if arm == "trace":
            proc = process_scores(row["completion"], species, c_corr)
            if not (proc["C"] == 1.0 and proc["K"] == 1.0 and proc["D"] == 1.0):
                failures.append(
                    {
                        "row_id": row["row_id"],
                        "kind": f"trace_CKD!=1:C={proc['C']},K={proc['K']},D={proc['D']}",
                    }
                )
    return {
        "passed": not failures,
        "failure_count": len(failures),
        "examples": failures[:20],
    }


def _dist(values: list[float]) -> dict[str, Any]:
    xs = sorted(float(x) for x in values)
    if not xs:
        return {"n": 0}
    n = len(xs)
    return {
        "n": n,
        "mean": round(sum(xs) / n, 3),
        "min": xs[0],
        "p50": xs[n // 2],
        "max": xs[-1],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build(args) -> dict[str, Any]:
    usable = _load_usable(args.usable)
    rng = random.Random(args.seed)
    rng.shuffle(usable)

    need = args.train_n + args.eval_n + args.dev_n
    instances: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    attempted = 0
    rejected = Counter()
    for rec in usable:
        if len(instances) >= need:
            break
        rid = rec.get("rhea_id")
        if rid in seen_ids:
            continue
        attempted += 1
        inst = _make_instance(rec, rng, args)
        if inst is None:
            rejected["corrupt_or_depth"] += 1
            continue
        seen_ids.add(rid)
        instances.append(inst)

    if len(instances) < need:
        raise ValueError(
            f"only {len(instances)} usable instances after corruption/depth filter "
            f"(need {need}); loosen --min_depth or --n_ops, or grow usable.jsonl"
        )

    train_inst = instances[: args.train_n]
    eval_inst = instances[args.train_n : args.train_n + args.eval_n]
    dev_inst = instances[args.train_n + args.eval_n : need]
    train_ids = {i["rhea_id"] for i in train_inst}
    eval_ids = {i["rhea_id"] for i in eval_inst}
    dev_ids = {i["rhea_id"] for i in dev_inst}
    if train_ids & eval_ids or train_ids & dev_ids or eval_ids & dev_ids:
        raise AssertionError("reaction leakage across splits")

    train_answer = [
        _materialize(inst, "answer", "train", i) for i, inst in enumerate(train_inst)
    ]
    train_trace = [
        _materialize(inst, "trace", "train", i) for i, inst in enumerate(train_inst)
    ]
    eval_rows = [_eval_row(inst, "eval", i) for i, inst in enumerate(eval_inst)]
    dev_rows = [_eval_row(inst, "dev", i) for i, inst in enumerate(dev_inst)]

    answer_audit = _audit_rows(train_answer, "answer")
    trace_audit = _audit_rows(train_trace, "trace")
    if not (answer_audit["passed"] and trace_audit["passed"]):
        raise AssertionError(
            "Rhea teacher audit failed: "
            + json.dumps(
                {"answer": answer_audit, "trace": trace_audit}, ensure_ascii=False
            )[:2000]
        )
    for inst in eval_inst + dev_inst:
        if is_balanced(inst["species"], inst["corrupt"]):
            raise AssertionError(
                f"eval/dev instance {inst['rhea_id']} corrupted reaction is already balanced"
            )

    summary = {
        "task": "rhea_repair",
        "data_version": args.data_version,
        "usable_source": args.usable,
        "n_ops": args.n_ops,
        "min_depth": args.min_depth,
        "max_species": args.max_species,
        "max_prompt_chars": args.max_prompt_chars,
        "seed": args.seed,
        "train_n": len(train_inst),
        "eval_n": len(eval_inst),
        "dev_n": len(dev_inst),
        "attempted_reactions": attempted,
        "rejected": dict(rejected),
        "reaction_disjoint": True,
        "edit_depth_dist": {
            "train": _dist([i["edit_depth"] for i in train_inst]),
            "eval": _dist([i["edit_depth"] for i in eval_inst]),
        },
        "edit_depth_hist_train": dict(
            sorted(Counter(i["edit_depth"] for i in train_inst).items())
        ),
        "n_species_dist": {
            "train": _dist([i["n_species"] for i in train_inst]),
            "eval": _dist([i["n_species"] for i in eval_inst]),
        },
        "teacher_audit": {"answer": answer_audit, "trace": trace_audit},
        "answer_format": "sparse_slot_coeff_v1",
        "prompt_format": "slot_table_v1",
        "system_answer_len": len(S_RHEA_ANSWER_V1),
        "system_trace_len": len(S_RHEA_TRACE_V1),
    }

    if not args.no_write:
        out = Path(args.output_root)
        ver = args.data_version
        _write_jsonl(out / "train" / "sft_answer.jsonl", train_answer)
        _write_jsonl(out / "train" / "sft_trace.jsonl", train_trace)
        _write_jsonl(out / "train" / "grpo_answer.jsonl", train_answer)
        _write_jsonl(out / "train" / "grpo_trace.jsonl", train_trace)
        _write_json(out / "eval" / "test.json", eval_rows)
        if dev_rows:
            _write_json(out / "eval" / "dev.json", dev_rows)
        _write_json(out / "audit_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usable", default=DEFAULT_USABLE)
    ap.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    ap.add_argument("--data_version", default=DATA_VERSION)
    ap.add_argument("--train_n", type=int, default=350)
    ap.add_argument("--eval_n", type=int, default=300)
    ap.add_argument("--dev_n", type=int, default=100)
    ap.add_argument("--n_ops", type=int, default=5)
    ap.add_argument("--min_depth", type=int, default=3)
    ap.add_argument("--depth_cap", type=int, default=4)
    ap.add_argument("--max_species", type=int, default=8)
    ap.add_argument("--max_prompt_chars", type=int, default=3200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="40 train / 20 eval")
    ap.add_argument("--no_write", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.train_n = 40
        args.eval_n = 20
    summary = build(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
