from __future__ import annotations

import logging
import os
from typing import Any

from codon_utils import (
    DEFAULT_SIMILARITY_WEIGHT,
    TARGET_CAI,
    completion_text,
    input_cds_for_idx,
    score_completion,
    target_cai_for_idx,
    target_cds_for_idx,
    target_gc_band_for_idx,
)

logger = logging.getLogger(__name__)


def get_codon_cai_reward(
    *,
    target_cai: float = TARGET_CAI,
    similarity_weight: float = DEFAULT_SIMILARITY_WEIGHT,
    answer_format: str | None = None,
):
    answer_format = answer_format or os.environ.get(
        "REPO_CODON_ANSWER_FORMAT", "sparse_edit_v1"
    )

    def reward(completions, prompts=None, **kwargs):
        scores = []
        agg = {
            "success": 0.0,
            "valid_cds": 0.0,
            "protein_equal": 0.0,
            "non_noop": 0.0,
            "codon_similarity": 0.0,
            "gc_in_band": 0.0,
            "valid_choices": 0.0,
            "C": 0.0,
            "K": 0.0,
            "D": 0.0,
            "process": 0.0,
            "answer_missing": 0.0,
            "target_cai": 0.0,
        }
        reasons: dict[str, int] = {}
        for idx, completion in enumerate(completions):
            comp = completion_text(completion)
            input_cds = input_cds_for_idx(idx, prompts, kwargs)
            target_cds = target_cds_for_idx(idx, kwargs)
            row_target_cai = target_cai_for_idx(idx, kwargs, target_cai)
            gc_min_count, gc_max_count = target_gc_band_for_idx(idx, kwargs)
            result = score_completion(
                comp,
                input_cds,
                target_cds=target_cds,
                target_cai=row_target_cai,
                similarity_weight=similarity_weight,
                answer_format=answer_format,
                gc_min_count=gc_min_count,
                gc_max_count=gc_max_count,
            )
            scores.append(float(result["reward"]))
            for key in agg:
                if key == "answer_missing":
                    agg[key] += 1.0 if not result.get("answer_cds") else 0.0
                elif key == "target_cai":
                    agg[key] += row_target_cai
                else:
                    agg[key] += float(result.get(key, 0.0) or 0.0)
            reason = str(result.get("reason") or "")
            reasons[reason] = reasons.get(reason, 0) + 1
        n = max(1, len(completions))
        reason_head = ",".join(
            f"{k}:{v}"
            for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        )
        logger.info(
            "[codon_cai_reward] n=%d target_cai=%.3f sim_w=%.2f format=%s "
            "reward=%.3f success=%.3f valid=%.3f protein=%.3f non_noop=%.3f "
            "sim=%.3f gc_band=%.3f choices=%.3f C=%.3f K=%.3f D=%.3f proc=%.3f missing=%.3f reasons=%s",
            len(completions),
            agg["target_cai"] / n,
            similarity_weight,
            answer_format,
            sum(scores) / n,
            agg["success"] / n,
            agg["valid_cds"] / n,
            agg["protein_equal"] / n,
            agg["non_noop"] / n,
            agg["codon_similarity"] / n,
            agg["gc_in_band"] / n,
            agg["valid_choices"] / n,
            agg["C"] / n,
            agg["K"] / n,
            agg["D"] / n,
            agg["process"] / n,
            agg["answer_missing"] / n,
            reason_head,
        )
        return scores

    reward.__name__ = "codon_cai"
    return reward


def score_codon_completion_for_eval(
    completion: str,
    row: dict[str, Any],
    *,
    target_cai: float = TARGET_CAI,
    similarity_weight: float = DEFAULT_SIMILARITY_WEIGHT,
    answer_format: str = "sparse_edit_v1",
) -> dict[str, Any]:
    return score_completion(
        completion,
        str(row.get("input_cds") or row.get("source_cds") or ""),
        target_cds=str(row.get("target_cds") or ""),
        target_cai=float(row.get("target_cai") or row.get("cai_target") or target_cai),
        similarity_weight=similarity_weight,
        answer_format=answer_format,
        gc_min_count=int(row["gc_min_count"])
        if row.get("gc_min_count") not in (None, "")
        else None,
        gc_max_count=int(row["gc_max_count"])
        if row.get("gc_max_count") not in (None, "")
        else None,
    )
