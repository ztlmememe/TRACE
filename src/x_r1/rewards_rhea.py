from __future__ import annotations

import logging
import os
from typing import Any

from rhea_repair_utils import (
    SIMILARITY_WEIGHT,
    completion_text,
    process_scores,
    score_rhea_answer,
    state_for_idx,
)

logger = logging.getLogger(__name__)


def get_rhea_repair_reward(*, similarity_weight: float | None = None):
    if similarity_weight is None:
        try:
            similarity_weight = float(
                os.environ.get("REPO_RHEA_SIM_WEIGHT", SIMILARITY_WEIGHT)
            )
        except (TypeError, ValueError):
            similarity_weight = SIMILARITY_WEIGHT

    def reward(completions, prompts=None, **kwargs):
        scores: list[float] = []
        agg = {
            "success": 0.0,
            "valid_parse": 0.0,
            "balanced": 0.0,
            "non_degenerate": 0.0,
            "similarity": 0.0,
            "n_changed": 0.0,
            "C": 0.0,
            "K": 0.0,
            "D": 0.0,
            "missing_state": 0.0,
        }
        reasons: dict[str, int] = {}
        for idx, completion in enumerate(completions):
            comp = completion_text(completion)
            state = state_for_idx(idx, kwargs)
            if state is None:
                scores.append(0.0)
                agg["missing_state"] += 1.0
                reasons["missing_state"] = reasons.get("missing_state", 0) + 1
                continue
            species = state["species"]
            c_corr = state["corrupt"]
            result = score_rhea_answer(
                comp, species, c_corr, similarity_weight=similarity_weight
            )
            scores.append(float(result["reward"]))
            for key in (
                "success",
                "valid_parse",
                "balanced",
                "non_degenerate",
                "similarity",
                "n_changed",
            ):
                agg[key] += float(result.get(key, 0.0) or 0.0)
            proc = process_scores(comp, species, c_corr)
            for key in ("C", "K", "D"):
                agg[key] += float(proc.get(key, 0.0) or 0.0)
            reason = str(result.get("reason") or "")
            reasons[reason] = reasons.get(reason, 0) + 1
        n = max(1, len(completions))
        reason_head = ",".join(
            f"{k}:{v}"
            for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        )
        logger.info(
            "[rhea_repair_reward] n=%d sim_w=%.2f reward=%.3f success=%.3f parse=%.3f "
            "balanced=%.3f nondegen=%.3f sim=%.3f n_changed=%.2f C=%.3f K=%.3f D=%.3f "
            "missing_state=%.0f reasons=%s",
            len(completions),
            similarity_weight,
            sum(scores) / n,
            agg["success"] / n,
            agg["valid_parse"] / n,
            agg["balanced"] / n,
            agg["non_degenerate"] / n,
            agg["similarity"] / n,
            agg["n_changed"] / n,
            agg["C"] / n,
            agg["K"] / n,
            agg["D"] / n,
            agg["missing_state"],
            reason_head,
        )
        return scores

    reward.__name__ = "rhea_repair"
    return reward


def score_rhea_completion_for_eval(
    completion: str,
    row: dict[str, Any],
    *,
    similarity_weight: float = SIMILARITY_WEIGHT,
) -> dict[str, Any]:
    species = row["species"]
    c_corr = row["corrupt"]
    out = score_rhea_answer(
        completion, species, c_corr, similarity_weight=similarity_weight
    )
    out.update(process_scores(completion, species, c_corr))
    return out
