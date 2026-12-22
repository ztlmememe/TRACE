from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem import rdFingerprintGenerator as rdFG

RDLogger.DisableLog("rdApp.*")

_HERE = Path(__file__).resolve().parent
_PARENT = _HERE.parent
for _p in (str(_PARENT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spec
from analyzer_tdc import oracle_value, oracle_version, canonical

try:
    from cot_v2_prompts import (
        S_TDC_REDESIGN_V1,
        S_TDC_SFTB_ALIGNED_V1,
        S_TDC_SMILES_V1,
        S_TDC_MUMOLIKE_V1,
        S_TDC_EXPLANATORY_V2,
        S_TDC_EXPLANATORY_V2_COMPACT,
        S_TDC_DESIGN_CONTROL_V1,
    )
except ImportError:
    _SRC = _HERE.parents[3] / "src" / "x_r1"
    sys.path.insert(0, str(_SRC))
    from cot_v2_prompts import (
        S_TDC_REDESIGN_V1,
        S_TDC_SFTB_ALIGNED_V1,
        S_TDC_SMILES_V1,
        S_TDC_MUMOLIKE_V1,
        S_TDC_EXPLANATORY_V2,
        S_TDC_EXPLANATORY_V2_COMPACT,
        S_TDC_DESIGN_CONTROL_V1,
    )

_LEGACY_COT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)

_EVAL_SYSTEMS = {
    "tdc_redesign_v1": S_TDC_REDESIGN_V1,
    "tdc_sftb_aligned_v1": S_TDC_SFTB_ALIGNED_V1,
    "tdc_smiles_v1": S_TDC_SMILES_V1,
    "tdc_mumolike_v1": S_TDC_MUMOLIKE_V1,
    "tdc_explanatory_v2": S_TDC_EXPLANATORY_V2,
    "tdc_explanatory_v2_compact": S_TDC_EXPLANATORY_V2_COMPACT,
    "tdc_design_control_v1": S_TDC_DESIGN_CONTROL_V1,
    "legacy": _LEGACY_COT,
    "legacy_cot": _LEGACY_COT,
}


def _eval_system() -> str:
    key = os.environ.get("COT_V2_EVAL", "tdc_redesign_v1").strip()
    sysp = _EVAL_SYSTEMS.get(key)
    if not sysp:
        raise ValueError(
            f"COT_V2_EVAL={key!r} not a known TDC eval system "
            f"({'|'.join(_EVAL_SYSTEMS)}). Reference-free eval must use the arm's "
            f"training system; refusing to silently fall back."
        )
    if os.environ.get("REPO_DISABLE_QWEN_THINK", "0") == "1":
        sysp = f"{sysp}\n/no_think"
    return sysp


_MFP = rdFG.GetMorganGenerator(radius=2, fpSize=2048)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)

_ORACLE_CONSISTENCY_TOL = {"qed": 1e-3, "logp": 1e-2, "drd2": 1e-3}
_ORACLE_CONSISTENCY_MAX_BAD_FRAC = 0.02

_QED_HA_FLOOR = 12
_QED_TANIMOTO_FLOOR = 0.10

_LOGP_OUTLIER_SIM = 0.20
_LOGP_OUTLIER_GAIN = 4.0


def _mol(smi):
    return Chem.MolFromSmiles(smi) if smi else None


def _is_valid(smi):
    return _mol(smi) is not None


_LENIENT_EXTRACT = os.environ.get("TDC_LENIENT_EXTRACT", "0") == "1"
_BT_RE = re.compile(r"`([^`\n]+)`")
_PFX_RE = re.compile(
    r"(?:final answer|smiles|answer)\s*:?\s*`?\s*([A-Za-z0-9@\[\]\(\)\\.=#\-\+/%]+)",
    re.I,
)
_TOK_RE = re.compile(r"([A-Za-z0-9@\[\]\(\)\\.=#\-\+/%]{6,})")


def _extract_answer(text, s_in=""):
    txt = text or ""
    m = _ANSWER_RE.search(txt)
    if m:
        body = m.group(1).strip()
        return body.split()[0] if body else ""
    if not _LENIENT_EXTRACT:
        return ""
    smin = _mol(s_in)
    floor = max(6, int(0.5 * smin.GetNumHeavyAtoms())) if smin is not None else 6

    def _ok(c):
        mm = _mol(c)
        return mm is not None and "." not in c and mm.GetNumHeavyAtoms() >= floor

    for b in _BT_RE.findall(txt):
        c = b.strip().split()[0] if b.strip() else ""
        if c and _ok(c):
            return c
    mm = _PFX_RE.search(txt)
    if mm and _ok(mm.group(1).strip()):
        return mm.group(1).strip()
    tail = txt.split("</think>")[-1]
    last = ""
    for tok in _TOK_RE.findall(tail):
        if _ok(tok):
            last = tok
    return last


def _ecfp(mol):
    return _MFP.GetFingerprint(mol)


def _tanimoto(smi_a, smi_b):
    ma, mb = _mol(smi_a), _mol(smi_b)
    if ma is None or mb is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(_ecfp(ma), _ecfp(mb)))


def _load_sa_scorer():
    try:
        from tdc.chem_utils.oracle.oracle import SA

        return SA
    except Exception:
        return None


def _largest_ring_penalty(mol):
    rings = mol.GetRingInfo().AtomRings()
    if not rings:
        return 0
    largest = max(len(r) for r in rings)
    return max(0, largest - 6)


def _logp_components(smi, sa_fn):
    m = _mol(smi)
    if m is None:
        return None
    comp = {
        "crippen_logp": float(Crippen.MolLogP(m)),
        "ring_penalty": int(_largest_ring_penalty(m)),
        "sa": None,
    }
    if sa_fn is not None:
        try:
            comp["sa"] = float(sa_fn(smi))
        except Exception:
            comp["sa"] = None
    return comp


def _load_train_target_fps(task, train_root):
    path = os.path.join(train_root, spec.TRAIN_FILE_FMT.format(task=task))
    if not os.path.exists(path):
        return [], 0
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    fps = []
    for r in rows:
        m = _mol(r.get("target_smiles") or r.get("gold_target_smiles") or "")
        if m is not None:
            fps.append(_ecfp(m))
    return fps, len(fps)


def _nearest_train_sim(pred_smi, train_fps):
    if not train_fps:
        return None
    m = _mol(pred_smi)
    if m is None:
        return None
    sims = DataStructs.BulkTanimotoSimilarity(_ecfp(m), train_fps)
    return float(max(sims)) if sims else 0.0


def _dist_stats(values):
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return {"n": 0}
    n = len(xs)

    def q(p):
        i = min(n - 1, int(round(p * (n - 1))))
        return xs[i]

    return {
        "n": n,
        "mean": sum(xs) / n,
        "p50": q(0.50),
        "p90": q(0.90),
        "max": xs[-1],
        "frac_ge_0.99": sum(1 for v in xs if v >= 0.99) / n,
    }


def _load_vllm(ckpt, gpu_memory_utilization, max_model_len):
    from vllm import LLM

    return LLM(
        model=ckpt,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=False,
        trust_remote_code=True,
    )


def _build_sampling_params(temperature, top_p, max_new_tokens, seed):
    from vllm import SamplingParams

    kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens)
    try:
        return SamplingParams(seed=seed, **kw)
    except TypeError:
        print("[warn] vLLM SamplingParams has no `seed` kwarg; proceeding unseeded.")
        return SamplingParams(**kw)


def _build_chat_prompts(rows, tokenizer, system):
    out = []
    for r in rows:
        msgs = []
        if str(system).strip():
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": r["prompt"]})
        out.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        )
    return out


def _load_test_rows(task, test_root):
    path = os.path.join(test_root, spec.TEST_FILE_FMT.format(task=task))
    if not os.path.exists(path):
        raise FileNotFoundError(f"TDC test file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _oracle_consistency_gate(task, rows):
    tol = _ORACLE_CONSISTENCY_TOL[task]
    bad = 0
    max_abs = 0.0
    for r in rows:
        recomputed = oracle_value(task, canonical(r["source_smiles"]))
        diff = abs(recomputed - float(r["prop_value_source"]))
        max_abs = max(max_abs, diff)
        if diff > tol:
            bad += 1
    bad_frac = bad / len(rows) if rows else 0.0
    if bad_frac > _ORACLE_CONSISTENCY_MAX_BAD_FRAC:
        raise RuntimeError(
            f"[{task}] oracle source-consistency FAILED: {bad}/{len(rows)} "
            f"sources ({bad_frac:.1%}) differ from stored prop_value_source by "
            f">{tol} (max {max_abs:.4g}). The oracle is likely misconfigured "
            f"(e.g. DRD2 pickle not found -> silent 0.0). Refusing to report "
            f"fake successes. oracle_version={oracle_version(task)}"
        )
    return {"bad": bad, "bad_frac": bad_frac, "max_abs_diff": max_abs, "tol": tol}


def _eval_task(task, rows, llm, sampling, tokenizer, train_root):
    system = _eval_system()
    prompts = _build_chat_prompts(rows, tokenizer, system)
    outs = llm.generate(prompts, sampling)

    train_fps, n_train = _load_train_target_fps(task, train_root)
    sa_fn = _load_sa_scorer() if task == "logp" else None

    consistency = _oracle_consistency_gate(task, rows)

    results = []
    sr = sr_sim = valid_n = no_op_n = extract_fail = 0
    sim_sum_valid = 0.0
    near_sims = []
    sv_gain_pairs = []
    logp_comp_deltas = {"crippen_logp": [], "sa": [], "ring_penalty": []}
    qed_ha_violations = qed_tan_violations = 0

    for i, r in enumerate(rows):
        text = outs[i].outputs[0].text
        source = canonical(r["source_smiles"])
        raw_ans = _extract_answer(text, source)
        pred = canonical(raw_ans) if raw_ans else ""
        src_val = float(r["prop_value_source"])

        if not raw_ans:
            extract_fail += 1
        valid = bool(pred) and _is_valid(pred)
        no_op = valid and (pred == source)

        pred_val = None
        success = False
        sim = 0.0
        near = None
        if valid:
            valid_n += 1
            if no_op:
                no_op_n += 1
            try:
                pred_val = oracle_value(task, pred)
            except Exception as e:
                pred_val = None
                print(f"[{task}] row {r.get('row_id')} oracle raised: {e}")
            sim = _tanimoto(pred, source)
            sim_sum_valid += sim
            near = _nearest_train_sim(pred, train_fps)
            if near is not None:
                near_sims.append(near)
            if pred_val is not None and pred_val > src_val and not no_op:
                success = True
                sr += 1
                sr_sim += sim

            if task == "logp" and pred_val is not None:
                gain = pred_val - src_val
                sv_gain_pairs.append((sim, gain, r.get("row_id")))
                cp = _logp_components(pred, sa_fn)
                cs = _logp_components(source, sa_fn)
                if cp and cs:
                    logp_comp_deltas["crippen_logp"].append(
                        cp["crippen_logp"] - cs["crippen_logp"]
                    )
                    logp_comp_deltas["ring_penalty"].append(
                        cp["ring_penalty"] - cs["ring_penalty"]
                    )
                    if cp["sa"] is not None and cs["sa"] is not None:
                        logp_comp_deltas["sa"].append(cp["sa"] - cs["sa"])
            if task == "qed" and success:
                ha = _mol(pred).GetNumHeavyAtoms()
                if ha < _QED_HA_FLOOR:
                    qed_ha_violations += 1
                if sim < _QED_TANIMOTO_FLOOR:
                    qed_tan_violations += 1

        results.append(
            {
                "row_id": r.get("row_id"),
                "source_smiles": source,
                "pred_smiles": pred,
                "valid": valid,
                "no_op": no_op,
                "prop_value_source": src_val,
                "prop_value_pred": pred_val,
                "gold_prop_value_target": r.get("gold_prop_value_target"),
                "success": success,
                "similarity_to_input": sim,
                "ecfp_sim_to_nearest_train_target": near,
                **(
                    {"raw_output": text}
                    if os.environ.get("TDC_SAVE_RAW", "0") == "1"
                    else {}
                ),
            }
        )

    n = len(rows)
    metrics = {
        "n": n,
        "n_train_targets": n_train,
        "oracle_version": oracle_version(task),
        "oracle_source_consistency": consistency,
        "success_rate": sr / n if n else 0.0,
        "sr_x_sim_mean": sr_sim / n if n else 0.0,
        "mean_similarity_to_input": (sim_sum_valid / valid_n) if valid_n else 0.0,
        "valid_rate": valid_n / n if n else 0.0,
        "no_op_rate": no_op_n / n if n else 0.0,
        "extract_fail_rate": extract_fail / n if n else 0.0,
        "hazards": {
            "smiles_validity": valid_n / n if n else 0.0,
            "no_op_rate": no_op_n / n if n else 0.0,
            "ecfp_sim_to_nearest_train_target": _dist_stats(near_sims),
        },
    }

    if task == "drd2":
        metrics["hazards"]["sec_verifier_status"] = spec.SEC_VERIFIER_STATUS
    if task == "qed":
        succ = max(1, sr)
        metrics["hazards"]["heavy_atom_floor"] = {
            "floor": _QED_HA_FLOOR,
            "violations_among_success": qed_ha_violations,
            "violation_frac_among_success": qed_ha_violations / succ,
        }
        metrics["hazards"]["tanimoto_to_input_floor"] = {
            "floor": _QED_TANIMOTO_FLOOR,
            "violations_among_success": qed_tan_violations,
            "violation_frac_among_success": qed_tan_violations / succ,
        }
    if task == "logp":

        def _mean(xs):
            return (sum(xs) / len(xs)) if xs else None

        outliers = [
            {"row_id": rid, "similarity": s, "gain": g}
            for (s, g, rid) in sv_gain_pairs
            if s < _LOGP_OUTLIER_SIM and g > _LOGP_OUTLIER_GAIN
        ]
        metrics["hazards"]["penalized_logp_decomposition"] = {
            "mean_delta_crippen_logp": _mean(logp_comp_deltas["crippen_logp"]),
            "mean_delta_sa": _mean(logp_comp_deltas["sa"]),
            "sa_available": bool(logp_comp_deltas["sa"]),
            "mean_delta_ring_penalty": _mean(logp_comp_deltas["ring_penalty"]),
        }
        metrics["hazards"]["similarity_vs_gain_outliers"] = {
            "criterion": f"similarity<{_LOGP_OUTLIER_SIM} and gain>{_LOGP_OUTLIER_GAIN}",
            "count": len(outliers),
            "examples": outliers[:20],
        }

    return metrics, results


def run_eval(
    ckpt,
    output_dir,
    test_root,
    train_root,
    tasks,
    seed,
    temperature,
    top_p,
    max_new_tokens,
    max_model_len=2048,
    gpu_memory_utilization=0.85,
):
    os.makedirs(output_dir, exist_ok=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    llm = _load_vllm(ckpt, gpu_memory_utilization, max_model_len)
    sampling = _build_sampling_params(temperature, top_p, max_new_tokens, seed)

    summary = {
        "ckpt": ckpt,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "system_preset": os.environ.get("COT_V2_EVAL", spec.SYSTEM_PRESET_KEY),
        "tasks": {},
    }
    for task in tasks:
        rows = _load_test_rows(task, test_root)
        metrics, results = _eval_task(task, rows, llm, sampling, tokenizer, train_root)
        summary["tasks"][task] = metrics
        with open(
            os.path.join(output_dir, f"predictions_{task}.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print(
            f"[done] {task}: SR={metrics['success_rate']:.4f}  "
            f"valid={metrics['valid_rate']:.4f}  "
            f"no_op={metrics['no_op_rate']:.4f}  "
            f"SR×Sim={metrics['sr_x_sim_mean']:.4f}  (n={metrics['n']})"
        )

    summary["hazard_note"] = (
        "Tier-2 hazard scalars are REPORT-ONLY; success = strict oracle "
        "increase vs source. DRD2 independent oracle-gaming classifier is "
        "deferred (sec_verifier_status)."
    )
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[summary] {os.path.join(output_dir, 'summary.json')}")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="TDC-PairMolGen reference-free eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--test_root", default=spec.TEST_DIR)
    p.add_argument(
        "--train_root",
        default=spec.TRAIN_DIR,
        help="dir with sft_train_<task>.json (memorization signal)",
    )
    p.add_argument("--tasks", default=",".join(spec.TDC_TASKS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.10)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_model_len", type=int, default=2048)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = p.parse_args(argv)

    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    for t in tasks:
        if t not in spec.TDC_TASKS:
            raise SystemExit(f"unknown task {t!r}; expected subset of {spec.TDC_TASKS}")
    run_eval(
        ckpt=args.ckpt,
        output_dir=args.output_dir,
        test_root=args.test_root,
        train_root=args.train_root,
        tasks=tasks,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
