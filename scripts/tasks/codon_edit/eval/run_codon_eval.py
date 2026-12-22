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

from codon_utils import DEFAULT_SIMILARITY_WEIGHT, TARGET_CAI, score_completion
from cot_v2_prompts import S_CODON_ANSWER_V1, S_CODON_TRACE_V1

SYSTEMS = {
    "codon_answer_v1": S_CODON_ANSWER_V1,
    "codon_trace_v1": S_CODON_TRACE_V1,
}
NUMERIC_FIELDS = [
    "reward",
    "outcome_reward",
    "success",
    "codon_similarity",
    "cai",
    "cai_in",
    "gc",
    "gc_in",
    "gc_count",
    "gc_count_in",
    "gc_min_count",
    "gc_max_count",
    "gc_in_band",
    "edit_count",
    "C",
    "K",
    "D",
    "process",
    "process_bonus",
    "valid_cds",
    "protein_equal",
    "non_noop",
    "length_match",
    "terminal_stop_unchanged",
    "valid_choices",
    "choice_length_fail",
    "choice_stop_fail",
    "choice_protein_fail",
    "target_cai",
]


def _load_rows(path: str):
    p = Path(path)
    if p.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return json.loads(p.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "row_id",
        "success",
        "codon_similarity",
        "reward",
        "outcome_reward",
        "C",
        "K",
        "D",
        "process",
        "target_cai",
        "valid_choices",
        "choices_reason",
        "choice_length_fail",
        "choice_stop_fail",
        "choice_protein_fail",
        "cai_in",
        "cai",
        "gc",
        "gc_in",
        "gc_count",
        "gc_count_in",
        "gc_min_count",
        "gc_max_count",
        "gc_in_band",
        "edit_count",
        "reason",
        "answer_format",
        "input_cds",
        "answer_raw",
        "answer_cds",
        "target_cds",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


def _load_prediction_completions(path: str, rows):
    raw = _load_rows(path)
    if isinstance(raw, dict) and "predictions" in raw:
        raw = raw["predictions"]
    if len(raw) != len(rows):
        raise ValueError(f"prediction count mismatch: {len(raw)} vs rows {len(rows)}")
    completions = []
    for item in raw:
        if isinstance(item, str):
            completions.append(item)
        else:
            completions.append(
                item.get("completion")
                or item.get("generated_text")
                or item.get("output")
                or item.get("text")
                or ""
            )
    return completions


def _generate(model_path: str, rows, system: str, args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = [_format_prompt(tokenizer, system, row["prompt"]) for row in rows]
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
    outputs = llm.generate(prompts, sampling)
    return [out.outputs[0].text for out in outputs]


def _score_rows(rows, completions, args):
    scored = []
    sums = {key: 0.0 for key in NUMERIC_FIELDS}
    reasons: dict[str, int] = {}
    trace_mode = args.system_preset == "codon_trace_v1"
    for row, completion in zip(rows, completions):
        row_target_cai = float(
            row.get("target_cai") or row.get("cai_target") or args.target_cai
        )
        gc_min_count = (
            int(row["gc_min_count"])
            if row.get("gc_min_count") not in (None, "")
            else None
        )
        gc_max_count = (
            int(row["gc_max_count"])
            if row.get("gc_max_count") not in (None, "")
            else None
        )
        score = score_completion(
            completion,
            row["input_cds"],
            target_cds=row.get("target_cds", ""),
            target_cai=row_target_cai,
            similarity_weight=args.similarity_weight,
            answer_format=args.answer_format,
            gc_min_count=gc_min_count,
            gc_max_count=gc_max_count,
        )
        record = {
            "row_id": row.get("row_id"),
            "prompt": row.get("prompt"),
            "input_cds": row.get("input_cds"),
            "target_cds": row.get("target_cds"),
            "target_cai": row_target_cai,
            "gc_min_count": gc_min_count,
            "gc_max_count": gc_max_count,
            "completion": completion,
            **score,
        }
        for key in sums:
            sums[key] += float(record.get(key, 0.0) or 0.0)
        reason = str(record.get("reason") or "")
        reasons[reason] = reasons.get(reason, 0) + 1
        scored.append(record)
    n = max(1, len(scored))
    summary = {key: value / n for key, value in sums.items()}
    summary.update(
        {
            "n": len(scored),
            "SR": summary["success"],
            "Sim": summary["codon_similarity"],
            "SRxSim": sum(
                float(r.get("success", 0.0)) * float(r.get("codon_similarity", 0.0))
                for r in scored
            )
            / n,
            "K_faithfulness": summary["K"] if trace_mode else None,
            "D_faithfulness": summary["D"] if trace_mode else None,
            "trace_mode": trace_mode,
            "answer_format": args.answer_format,
            "reasons": reasons,
        }
    )
    return scored, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Codon eval json/jsonl rows")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_path")
    ap.add_argument(
        "--predictions_json", help="score existing completions instead of generating"
    )
    ap.add_argument(
        "--system_preset",
        default=os.environ.get("CODON_EVAL_SYSTEM_PRESET", "codon_trace_v1"),
    )
    ap.add_argument("--target_cai", type=float, default=TARGET_CAI)
    ap.add_argument(
        "--similarity_weight", type=float, default=DEFAULT_SIMILARITY_WEIGHT
    )
    ap.add_argument(
        "--answer_format",
        default=os.environ.get("REPO_CODON_ANSWER_FORMAT", "sparse_edit_v1"),
    )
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
        raise ValueError(f"unknown Codon system preset: {args.system_preset}")
    if os.environ.get("REPO_DISABLE_QWEN_THINK", "0") == "1":
        system = f"{system}\n/no_think"

    if args.predictions_json:
        completions = _load_prediction_completions(args.predictions_json, rows)
    else:
        if not args.model_path:
            raise ValueError(
                "--model_path is required unless --predictions_json is set"
            )
        completions = _generate(args.model_path, rows, system, args)

    results, summary = _score_rows(rows, completions, args)
    out = Path(args.output_dir)
    _write_json(out / "predictions.json", results)
    _write_csv(out / "predictions.csv", results)
    _write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
