from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_SRC = _REPO / "src" / "x_r1"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rhea_repair_utils import SIMILARITY_WEIGHT, SYSTEMS
from rewards_rhea import score_rhea_completion_for_eval

NUMERIC = [
    "reward",
    "success",
    "valid_parse",
    "balanced",
    "non_degenerate",
    "similarity",
    "n_changed",
    "C",
    "K",
    "D",
]


def _load_rows(path: str):
    p = Path(path)
    if p.suffix == ".jsonl":
        return [
            json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
    return json.loads(p.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "row_id",
        "rhea_id",
        "edit_depth",
        "success",
        "similarity",
        "reward",
        "balanced",
        "non_degenerate",
        "n_changed",
        "C",
        "K",
        "D",
        "reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _format_prompt(tokenizer, system: str, user: str) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    if (
        hasattr(tokenizer, "apply_chat_template")
        and tokenizer.chat_template is not None
    ):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        f"{system}\n\nUser: {user}\nAssistant:"
        if system
        else f"User: {user}\nAssistant:"
    )


def _generate(model_path, rows, system, args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = [_format_prompt(tok, system, r["prompt"]) for r in rows]
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    return [o.outputs[0].text for o in llm.generate(prompts, sampling)]


def _score(rows, completions, args):
    trace_mode = args.system_preset == "rhea_trace_v1"
    scored = []
    sums = {k: 0.0 for k in NUMERIC}
    reasons: dict[str, int] = {}
    for row, comp in zip(rows, completions):
        res = score_rhea_completion_for_eval(
            comp, row, similarity_weight=args.similarity_weight
        )
        rec = {
            "row_id": row.get("row_id"),
            "rhea_id": row.get("rhea_id"),
            "edit_depth": row.get("edit_depth"),
            "completion": comp,
            **res,
        }
        for k in sums:
            sums[k] += float(rec.get(k, 0.0) or 0.0)
        reasons[str(rec.get("reason") or "")] = (
            reasons.get(str(rec.get("reason") or ""), 0) + 1
        )
        scored.append(rec)
    n = max(1, len(scored))
    summary = {k: sums[k] / n for k in NUMERIC}
    summary.update(
        {
            "n": len(scored),
            "SR": summary["success"],
            "Sim": summary["similarity"],
            "SRxSim": sum(
                float(r.get("success", 0.0)) * float(r.get("similarity", 0.0))
                for r in scored
            )
            / n,
            "K_faithfulness": summary["K"] if trace_mode else None,
            "D_faithfulness": summary["D"] if trace_mode else None,
            "trace_mode": trace_mode,
            "reasons": reasons,
        }
    )
    return scored, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_path")
    ap.add_argument("--predictions_json")
    ap.add_argument(
        "--system_preset",
        default=os.environ.get("RHEA_EVAL_SYSTEM_PRESET", "rhea_trace_v1"),
    )
    ap.add_argument("--similarity_weight", type=float, default=SIMILARITY_WEIGHT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.10)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = ap.parse_args()

    rows = _load_rows(args.data)
    system = SYSTEMS.get(args.system_preset)
    if system is None:
        raise ValueError(f"unknown Rhea system preset: {args.system_preset}")
    if os.environ.get("REPO_DISABLE_QWEN_THINK", "0") == "1":
        system = f"{system}\n/no_think"

    if args.predictions_json:
        raw = _load_rows(args.predictions_json)
        if isinstance(raw, dict) and "predictions" in raw:
            raw = raw["predictions"]
        if len(raw) != len(rows):
            raise ValueError(f"prediction count mismatch: {len(raw)} vs {len(rows)}")
        completions = [
            x if isinstance(x, str) else (x.get("completion") or x.get("text") or "")
            for x in raw
        ]
    else:
        if not args.model_path:
            raise ValueError("--model_path required unless --predictions_json set")
        completions = _generate(args.model_path, rows, system, args)

    results, summary = _score(rows, completions, args)
    out = Path(args.output_dir)
    _write_json(out / "predictions.json", results)
    _write_csv(out / "predictions.csv", results)
    _write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
