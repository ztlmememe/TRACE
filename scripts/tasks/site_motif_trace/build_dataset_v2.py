from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyzer import analyze
from local_diff import build_local_diff
from template_render_local_diff_v2 import render


THINK_PAT = re.compile(r"<think>(.*?)</think>", re.S)
ANS_PAT = re.compile(r"<answer>(.*?)</answer>", re.S)
OPS_PAT = re.compile(
    r"\bOps:|add_atom|remove_atom|form_bond|modify_bond|break_bond\b", re.I
)


def canonical(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi or "")
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _integrity_flags(row: dict, completion: str, expected_regions: int) -> dict:
    think = THINK_PAT.findall(completion)
    ans = ANS_PAT.findall(completion)
    ans_ok = bool(ans) and canonical(ans[0].strip()) == canonical(row["target_smiles"])
    return {
        "answer_canonical_equal": ans_ok,
        "think_count": len(think),
        "answer_count": len(ans),
        "single_think_answer": len(think) == 1 and len(ans) == 1,
        "ops_violation": bool(OPS_PAT.search(think[0] if think else completion)),
        "local_steps_match_regions": expected_regions == completion.count("Site:"),
    }


def build(
    src: Path,
    dst: Path,
    limit: int | None = None,
    per_task_limit: int | None = None,
    strict_full: bool = False,
) -> dict:
    t0 = time.time()
    counters = {
        "tasks": Counter(),
        "answer_ok": 0,
        "single_tags": 0,
        "ops_clean": 0,
        "steps_match": 0,
        "fragment_status": Counter(),
        "edit_complexity": Counter(),
        "site_grounding_status": Counter(),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    per_task_done: dict[str, int] = {}
    n = 0
    failures: list[dict] = []

    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row["task"]
            if (
                per_task_limit is not None
                and per_task_done.get(task, 0) >= per_task_limit
            ):
                continue
            per_task_done[task] = per_task_done.get(task, 0) + 1

            diff = analyze(row)
            local = build_local_diff(row, diff)
            completion, meta = render(row, diff, local)
            flags = _integrity_flags(
                row, completion, local.deterministic_changed_regions
            )

            out = dict(row)
            out["completion"] = completion
            out["trace_variant"] = "site_motif_local_diff_v2"
            out["source_row_id"] = row["row_id"]
            out["original_row_id"] = row["row_id"]
            out["target_motif"] = diff.target_motif
            out.update(meta)
            out["diff_stats"] = {
                "heavy_atom_delta": diff.heavy_atom_delta,
                "heteroatom_delta": diff.heteroatom_delta,
                "ring_count_delta": diff.ring_count_delta,
                "aromatic_ring_delta": diff.aromatic_ring_delta,
                "hba_delta": diff.hba_delta,
                "hbd_delta": diff.hbd_delta,
                "logp_delta": round(diff.logp_delta, 3),
                "mr_delta": round(diff.mr_delta, 3),
                "qed_delta": round(diff.qed_delta, 3),
                "group_delta_nonzero": {
                    g: d for g, d in diff.group_delta.items() if d != 0
                },
            }
            out["audit_flags"] = flags
            out["trainable"] = True

            bad = (
                not flags["answer_canonical_equal"]
                or not flags["single_think_answer"]
                or flags["ops_violation"]
                or not flags["local_steps_match_regions"]
                or out["site_grounding_status"] not in ("unique", "disambiguated")
            )
            if bad and len(failures) < 20:
                failures.append(
                    {
                        "row_id": row["row_id"],
                        "task": task,
                        "flags": flags,
                        "site_grounding_status": out["site_grounding_status"],
                        "fragment_extraction_status": out["fragment_extraction_status"],
                    }
                )

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            n += 1
            counters["tasks"][task] += 1
            counters["answer_ok"] += int(flags["answer_canonical_equal"])
            counters["single_tags"] += int(flags["single_think_answer"])
            counters["ops_clean"] += int(not flags["ops_violation"])
            counters["steps_match"] += int(flags["local_steps_match_regions"])
            counters["fragment_status"][out["fragment_extraction_status"]] += 1
            counters["edit_complexity"][out["edit_complexity"]] += 1
            counters["site_grounding_status"][out["site_grounding_status"]] += 1

            if limit is not None and n >= limit:
                break

    stats = {
        "n": n,
        "elapsed_sec": round(time.time() - t0, 2),
        "answer_canonical_equal": counters["answer_ok"],
        "single_think_answer": counters["single_tags"],
        "ops_clean": counters["ops_clean"],
        "local_steps_match_regions": counters["steps_match"],
        "task_counts": dict(counters["tasks"]),
        "fragment_extraction_status": dict(counters["fragment_status"]),
        "edit_complexity": dict(counters["edit_complexity"]),
        "site_grounding_status": dict(counters["site_grounding_status"]),
        "failures": failures,
        "dst": str(dst),
    }
    if strict_full and failures:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        raise SystemExit("strict full build failed integrity checks")
    return stats
