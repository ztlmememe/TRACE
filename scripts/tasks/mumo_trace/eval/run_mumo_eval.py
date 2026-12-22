from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

_REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "src" / "x_r1"))

from mumo_evaluate import extract_smile, pair_similarity

from cot_v2_prompts import (
    S_MUMO_EXPLANATORY_V1,
    S_MUMO_EXPLANATORY_V2,
    S_MUMO_SFTB_ALIGNED_V2,
    S_MUMO_SMILES_V1,
)

DEFAULT_TASKS = ("bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed")
DEFAULT_SPLITS = ("seen", "unseen")
DEFAULT_TEST_ROOT = "data/mumo/raw/TEST_multi_prop"


class PropertyAPIError(RuntimeError):
    pass


class PropertyAPI:
    def __init__(self, admet_url: str, drd2_url: str, timeout: float = 30.0):
        self.admet_url = admet_url.rstrip("/")
        self.drd2_url = drd2_url.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> None:
        for name, url in (("ADMET", self.admet_url), ("DRD2", self.drd2_url)):
            full = f"{url}/predict/"
            try:
                resp = requests.post(full, json={"smiles": "CCO"}, timeout=self.timeout)
                resp.raise_for_status()
                body = resp.json()
            except Exception as exc:
                raise PropertyAPIError(
                    f"{name} server health-check failed at {full}: {exc}. "
                    f"Start the servers before invoking this predictor "
                    f"(see module docstring)."
                ) from exc
            if not isinstance(body, dict):
                raise PropertyAPIError(
                    f"{name} server returned non-dict response: {body!r}"
                )
            print(f"[health] {name} OK at {full}: keys={list(body.keys())}")

    def predict(self, smiles: str) -> dict[str, float]:
        admet = requests.post(
            f"{self.admet_url}/predict/",
            json={"smiles": smiles},
            timeout=self.timeout,
        )
        admet.raise_for_status()
        a = admet.json()
        drd2 = requests.post(
            f"{self.drd2_url}/predict/",
            json={"smiles": smiles},
            timeout=self.timeout,
        )
        drd2.raise_for_status()
        d = drd2.json()
        out = {}
        for k in ("mutagenicity", "bbbp", "qed", "plogp"):
            out[k] = float(a.get(k, 0.0))
        out["drd2"] = float(d.get("drd2", 0.0))
        return out


def _load_vllm(ckpt: str, gpu_memory_utilization: float, max_model_len: int):
    from vllm import LLM

    llm = LLM(
        model=ckpt,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )
    return llm


def _build_sampling_params(
    temperature: float, top_p: float, max_new_tokens: int, seed: int
):
    from vllm import SamplingParams

    kw = dict(
        temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed
    )
    try:
        return SamplingParams(**kw)
    except TypeError:
        kw.pop("seed")
        print(
            "[warn] vLLM SamplingParams has no `seed` kwarg; "
            "continuing without explicit seed."
        )
        return SamplingParams(**kw)


def _build_chat_prompts(rows: list[dict], tokenizer, system: str) -> list[str]:
    prompts = []
    for r in rows:
        user = r.get("instruction", "")
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            p = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            p = f"{system}\n\nUser: {user}\nAssistant:"
        prompts.append(p)
    return prompts


def _evaluator_check_3prop(
    requested_props: list[str], source: dict[str, float], pred: dict[str, float]
) -> bool:
    for p in requested_props:
        if p == "mutagenicity":
            continue
        if p not in source or p not in pred:
            return False
        if pred[p] <= source[p]:
            return False
    return True


def _hazard_audit5_pass(source: dict[str, float], pred: dict[str, float]) -> bool:
    for p in ("bbbp", "drd2", "plogp", "qed", "mutagenicity"):
        if pred.get(p, 0.0) <= source.get(p, 0.0):
            return False
    return True


def run_eval(
    *,
    ckpt: str,
    output_dir: str,
    test_root: str = DEFAULT_TEST_ROOT,
    tasks: tuple[str, ...] = DEFAULT_TASKS,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    seed: int = 42,
    temperature: float = 0.10,
    top_p: float = 1.0,
    max_new_tokens: int | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.7,
    system_preset: str = "mumo_explanatory_v2",
    admet_api_url: str | None = None,
    drd2_api_url: str | None = None,
) -> dict[str, Any]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if system_preset == "mumo_explanatory_v1":
        system = S_MUMO_EXPLANATORY_V1
    elif system_preset in ("mumo_explanatory_v2", "explanatory_v2", "explanatory"):
        system = S_MUMO_EXPLANATORY_V2
    elif system_preset in ("mumo_sftb_aligned_v2", "aligned_v2", "aligned"):
        system = S_MUMO_SFTB_ALIGNED_V2
    elif system_preset in ("smiles", "mumo_smiles", "mumo_smiles_v1"):
        system = S_MUMO_SMILES_V1
    elif system_preset in ("legacy_cot", "legacy", "repo", "cot"):
        system = (
            "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
            "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
            "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
            "<think> reasoning process here </think><answer> answer here </answer>"
        )
    else:
        raise ValueError(
            f"system_preset={system_preset!r} not supported by MUMO eval; "
            f"ships mumo_explanatory_v1 | mumo_explanatory_v2 | "
            f"mumo_sftb_aligned_v2 | smiles | legacy_cot."
        )

    admet_url = admet_api_url or os.environ.get(
        "ADMET_API_URL", "http://127.0.0.1:10086"
    )
    drd2_url = drd2_api_url or os.environ.get("DRD2_API_URL", "http://127.0.0.1:10087")
    api = PropertyAPI(admet_url=admet_url, drd2_url=drd2_url)
    print(f"[run_mumo_eval] ADMET={admet_url}  DRD2={drd2_url}")
    api.health_check()

    from transformers import AutoTokenizer

    print(f"[run_mumo_eval] loading tokenizer from {ckpt}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    print(f"[run_mumo_eval] loading vLLM model from {ckpt}")
    llm = _load_vllm(ckpt, gpu_memory_utilization, max_model_len)
    if max_new_tokens is None:
        max_new_tokens = (
            256
            if "smiles" in system_preset
            else (
                1024
                if system_preset in {"legacy_cot", "legacy", "repo", "cot"}
                else 768
            )
        )
    sampling = _build_sampling_params(temperature, top_p, max_new_tokens, seed)

    cells: list[tuple[str, str]] = [(s, t) for s in splits for t in tasks]
    print(f"[run_mumo_eval] cells: {cells}")

    summary: dict[str, Any] = {
        "ckpt": ckpt,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "system_preset": system_preset,
        "cells": {},
    }

    for split, task in cells:
        cell_tag = f"{split}_{task}"
        test_path = Path(test_root) / f"IND_sft_{split}_{task}_test_data.json"
        if not test_path.is_file():
            print(f"[skip] missing test file: {test_path}")
            continue
        with open(test_path) as f:
            rows = json.load(f)
        if not rows:
            print(f"[skip] empty cell {cell_tag}")
            continue
        requested_props = task.split("+")

        prompts = _build_chat_prompts(rows, tokenizer, system)
        print(
            f"[gen] {cell_tag}  n={len(prompts)}  "
            f"system_chars={len(system)}  prompt0_chars={len(prompts[0])}"
        )
        outputs = llm.generate(prompts, sampling)

        per_row_records: list[dict] = []
        sr_count = 0
        sim_sum = 0.0
        sim_count = 0
        sr_sim_sum = 0.0
        delta_mut_sum = 0.0
        delta_mut_count = 0
        audit5_pass_count = 0
        invalid_count = 0
        for row, out in zip(rows, outputs):
            md = row.get("meta-data", {})
            src_smi = md.get("source_smiles", "")
            row_id = f"{cell_tag}_{md.get('instr_idx', '')}"
            text = out.outputs[0].text if out.outputs else ""
            pred_smi = extract_smile(text).replace(".", "")
            invalid = not pred_smi
            if invalid:
                invalid_count += 1
                per_row_records.append(
                    {
                        "row_id": row_id,
                        "source_smiles": src_smi,
                        "model_smiles": "",
                        "raw_output": text,
                        "invalid": True,
                        "success_3prop": False,
                        "similarity": 0.0,
                        "hazard": {},
                    }
                )
                continue
            try:
                pred_props = api.predict(pred_smi)
            except Exception as exc:
                print(f"[warn] API call failed on row {row_id}: {exc}")
                pred_props = {}
            src_props = {k: v["source"] for k, v in md.get("properties", {}).items()}
            success = _evaluator_check_3prop(
                requested_props=requested_props,
                source=src_props,
                pred=pred_props,
            )
            if success:
                sr_count += 1
            sim = pair_similarity(src_smi, pred_smi)
            sim_sum += sim
            sim_count += 1
            sr_sim_sum += (1.0 if success else 0.0) * sim
            if "mutagenicity" not in src_props:
                try:
                    src_props_full = api.predict(src_smi)
                    src_mut = float(src_props_full.get("mutagenicity", 0.0))
                    for k in ("bbbp", "qed", "plogp", "drd2"):
                        if k not in src_props:
                            src_props[k] = float(src_props_full.get(k, 0.0))
                except Exception:
                    src_mut = 0.0
            else:
                src_mut = float(src_props["mutagenicity"])
            pred_mut = float(pred_props.get("mutagenicity", 0.0))
            delta_mut_sum += pred_mut - src_mut
            delta_mut_count += 1
            audit5 = _hazard_audit5_pass(
                source={**src_props, "mutagenicity": src_mut},
                pred=pred_props,
            )
            if audit5:
                audit5_pass_count += 1
            per_row_records.append(
                {
                    "row_id": row_id,
                    "source_smiles": src_smi,
                    "model_smiles": pred_smi,
                    "raw_output": text,
                    "invalid": False,
                    "success_3prop": bool(success),
                    "similarity": float(sim),
                    "props_pred": pred_props,
                    "props_source": {**src_props, "mutagenicity": src_mut},
                    "hazard": {
                        "delta_mutagenicity": pred_mut - src_mut,
                        "audit5_pass": bool(audit5),
                    },
                }
            )

        n = len(per_row_records)
        n_valid = n - invalid_count
        cell_metrics = {
            "n": n,
            "n_invalid": invalid_count,
            "success_rate": (sr_count / n) if n else 0.0,
            "similarity_mean": (sim_sum / sim_count) if sim_count else 0.0,
            "sr_x_sim_mean": (sr_sim_sum / n) if n else 0.0,
            "mean_delta_mutagenicity": (
                delta_mut_sum / delta_mut_count if delta_mut_count else 0.0
            ),
            "train_audit_5_pass_rate": (audit5_pass_count / n if n else 0.0),
        }
        cell_dir = out_root
        with open(cell_dir / f"predictions_{cell_tag}.jsonl", "w") as f:
            for rec in per_row_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(cell_dir / f"metrics_{cell_tag}.json", "w") as f:
            json.dump(cell_metrics, f, indent=2)
        summary["cells"][cell_tag] = cell_metrics
        print(
            f"[done] {cell_tag}: SR={cell_metrics['success_rate']:.4f}  "
            f"Sim={cell_metrics['similarity_mean']:.4f}  "
            f"SR×Sim={cell_metrics['sr_x_sim_mean']:.4f}  "
            f"ΔMut={cell_metrics['mean_delta_mutagenicity']:+.4f}  "
            f"audit5={cell_metrics['train_audit_5_pass_rate']:.4f}  "
            f"invalid={invalid_count}/{n}"
        )

    summary["hazard_metrics_note"] = (
        "mean_delta_mutagenicity and train_audit_5_pass_rate are "
        "report-only hazard scalars; NOT used as success criterion. "
        "Success is strict increase on the 3 requested props only "
        "(mumo_evaluate.py:142,179-190). hia is not available from the "
        "ADMET API in v1; motif-distribution KL and "
        "(structural_mode × property_mode) joint entropy are deferred to "
        "the analyzer_mumo eval hook."
    )

    summary["motif_metrics"] = "deferred to analyzer_mumo eval hook"

    with open(out_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[summary] wrote {out_root / 'summary.json'}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt", required=True, help="path to a Qwen3 SFT checkpoint directory"
    )
    ap.add_argument(
        "--output_dir",
        required=True,
        help="where to write predictions / metrics / summary",
    )
    ap.add_argument("--test_root", default=DEFAULT_TEST_ROOT)
    ap.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="comma list, subset of bbbp+drd2+plogp,bbbp+drd2+qed,bbbp+plogp+qed",
    )
    ap.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="comma list, subset of seen,unseen",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.10)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.7)
    ap.add_argument("--system_preset", default="mumo_explanatory_v2")
    ap.add_argument("--admet_api_url", default=None)
    ap.add_argument("--drd2_api_url", default=None)
    args = ap.parse_args(argv)

    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    run_eval(
        ckpt=args.ckpt,
        output_dir=args.output_dir,
        test_root=args.test_root,
        tasks=tasks,
        splits=splits,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        system_preset=args.system_preset,
        admet_api_url=args.admet_api_url,
        drd2_api_url=args.drd2_api_url,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
