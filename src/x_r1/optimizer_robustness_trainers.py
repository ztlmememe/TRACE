from __future__ import annotations

import math
import os
from typing import Sequence


EXPECTED_TOMG_GROUP_SIZE = 8
EXPECTED_TOMG_BETA = 0.04


def length_normalized_log_ratio(
    new_logps: Sequence[float],
    old_logps: Sequence[float],
    mask: Sequence[int | bool],
) -> float:
    if not (len(new_logps) == len(old_logps) == len(mask)):
        raise ValueError("new_logps, old_logps, and mask must have the same length")
    denom = sum(1 for m in mask if m)
    if denom <= 0:
        raise ValueError("mask selects no response tokens")
    return sum((n - o) for n, o, m in zip(new_logps, old_logps, mask) if m) / denom


def clipped_surrogate(ratio: float, advantage: float, epsilon: float = 0.2) -> float:
    clipped = min(max(ratio, 1.0 - epsilon), 1.0 + epsilon)
    return min(ratio * advantage, clipped * advantage)


def gspo_sequence_surrogate(
    new_logps: Sequence[float],
    old_logps: Sequence[float],
    mask: Sequence[int | bool],
    advantage: float,
    epsilon: float = 0.2,
) -> float:
    ratio = math.exp(length_normalized_log_ratio(new_logps, old_logps, mask))
    return clipped_surrogate(ratio, advantage, epsilon)


def cispo_token_objective(
    new_logp: float,
    old_logp: float,
    advantage: float,
    epsilon_high: float = 5.0,
) -> float:
    if epsilon_high <= 0:
        raise ValueError("epsilon_high must be positive")
    ratio = min(math.exp(new_logp - old_logp), epsilon_high)
    return ratio * advantage * new_logp


def rloo_leave_one_out_advantages(
    rewards: Sequence[float],
    group_size: int = EXPECTED_TOMG_GROUP_SIZE,
) -> list[float]:
    if group_size <= 1:
        raise ValueError("RLOO requires group_size > 1")
    if len(rewards) % group_size != 0:
        raise ValueError("number of rewards must be divisible by group_size")
    out: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(x) for x in rewards[start : start + group_size]]
        total = sum(group)
        out.extend(r - ((total - r) / (group_size - 1)) for r in group)
    return out


def rloo_group_normalized_advantages(
    rewards: Sequence[float],
    group_size: int = EXPECTED_TOMG_GROUP_SIZE,
    epsilon: float = 1e-4,
) -> list[float]:
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    raw = rloo_leave_one_out_advantages(rewards, group_size)
    out: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(x) for x in rewards[start : start + group_size]]
        mean = sum(group) / group_size
        variance = sum((x - mean) ** 2 for x in group) / (group_size - 1)
        denom = math.sqrt(variance) + epsilon
        out.extend(value / denom for value in raw[start : start + group_size])
    return out


def assert_tomg_audit_hparams(
    num_generations: int,
    beta: float,
    expected_beta: float = EXPECTED_TOMG_BETA,
) -> None:
    if int(num_generations) != EXPECTED_TOMG_GROUP_SIZE:
        raise ValueError(
            f"TOMG optimizer robustness requires num_generations="
            f"{EXPECTED_TOMG_GROUP_SIZE}; got {num_generations}"
        )
    if float(expected_beta) not in {EXPECTED_TOMG_BETA, 0.06, 0.1}:
        raise ValueError(f"unsupported TOMG audit beta={expected_beta}")
    if abs(float(beta) - float(expected_beta)) > 1e-9:
        raise ValueError(
            f"TOMG optimizer robustness requires beta={expected_beta}; got {beta}"
        )


def _load_torch_and_base():
    import torch

    from x_grpo_trainer import XGRPOTrainer

    return torch, XGRPOTrainer


def _masked_sequence_mean(tensor, mask):
    return (tensor * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)


def _masked_batch_mean(torch, tensor, mask):
    if tensor.shape[1] == 1:
        return tensor.mean()
    return (tensor * mask).sum() / mask.sum().clamp(min=1.0)


def _epsilon_pair(trainer):
    low = float(
        getattr(trainer, "epsilon_low", None) or getattr(trainer, "epsilon", 0.2)
    )
    high = float(
        getattr(trainer, "epsilon_high", None) or getattr(trainer, "epsilon", 0.2)
    )
    return low, high


def _validate_rollout_logps(inputs, objective_name: str):
    sampling = inputs.get("sampling_per_token_logps")
    if sampling is None:
        raise RuntimeError(
            f"[{objective_name}] sampling_per_token_logps missing. The audit requires old "
            "logprobs from the rollout policy; enable vLLM importance-sampling logprob capture "
            "rather than approximating with current-policy detach()."
        )
    return sampling


def _common_forward(trainer, torch, model, inputs):
    prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
    completion_ids, completion_mask = (
        inputs["completion_ids"],
        inputs["completion_mask"],
    )
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
    logits_to_keep = completion_ids.size(1)
    mask = (
        completion_mask if not trainer.tools else completion_mask * inputs["tool_mask"]
    )

    per_token_logps, entropies = trainer._get_per_token_logps_and_entropies(
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        compute_entropy=True,
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
        num_images=inputs.get("num_images"),
        pixel_attention_mask=inputs.get("pixel_attention_mask"),
        image_sizes=inputs.get("image_sizes"),
        token_type_ids=inputs.get("token_type_ids"),
    )
    return per_token_logps, entropies, mask


def _append_metric(trainer, mode: str, key: str, value) -> None:
    try:
        trainer._metrics[mode][key].append(value)
    except Exception:
        pass


def make_gspo_trainer_class():
    torch, BaseTrainer = _load_torch_and_base()

    class XGSPOTrainer(BaseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert_tomg_audit_hparams(self.num_generations, self.beta)
            if not getattr(self, "use_vllm", False):
                raise ValueError(
                    "[GSPO] TOMG optimizer robustness requires use_vllm=true"
                )
            print(
                "[XGSPOTrainer] sequence ratio = exp(mean_t(logp_new-logp_rollout)); "
                f"num_generations={self.num_generations} beta={self.beta}",
                flush=True,
            )

        def _compute_loss(self, model, inputs):
            rollout_logps = _validate_rollout_logps(inputs, "GSPO")
            per_token_logps, entropies, mask = _common_forward(
                self, torch, model, inputs
            )

            advantages = inputs["advantages"]
            if advantages.dim() != 1:
                raise RuntimeError(
                    "[GSPO] expected sequence-level advantages with shape (B,)"
                )

            log_ratio = _masked_sequence_mean(per_token_logps - rollout_logps, mask)
            ratio = torch.exp(log_ratio)
            eps_low, eps_high = _epsilon_pair(self)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages)

            if self.beta != 0.0:
                ref_per_token_logps = inputs["ref_per_token_logps"]
                per_token_kl = (
                    torch.exp(ref_per_token_logps - per_token_logps)
                    - (ref_per_token_logps - per_token_logps)
                    - 1
                )
                kl_loss = _masked_sequence_mean(per_token_kl, mask)
            else:
                per_token_kl = None
                kl_loss = torch.zeros_like(policy_loss)

            mode = "train" if self.model.training else "eval"
            normalizer = (
                self.current_gradient_accumulation_steps if mode == "train" else 1.0
            )
            loss = (policy_loss + self.beta * kl_loss).mean() / normalizer

            mean_entropy = _masked_batch_mean(torch, entropies, mask)
            _append_metric(
                self,
                mode,
                "entropy",
                self.accelerator.gather(mean_entropy).nanmean().item(),
            )
            if per_token_kl is not None:
                mean_kl = _masked_batch_mean(torch, per_token_kl, mask)
                _append_metric(
                    self, mode, "kl", self.accelerator.gather(mean_kl).nanmean().item()
                )
            _append_metric(
                self,
                mode,
                "gspo/seq_ratio_mean",
                self.accelerator.gather(ratio.mean()).nanmean().item(),
            )
            _append_metric(
                self,
                mode,
                "gspo/seq_ratio_clip_frac",
                self.accelerator.gather(
                    ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).float().mean()
                )
                .nanmean()
                .item(),
            )
            return loss

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            if return_outputs:
                raise ValueError("XGSPOTrainer does not support returning outputs")
            return self._compute_loss(model, inputs)

    return XGSPOTrainer


def make_rloo_trainer_class():
    torch, BaseTrainer = _load_torch_and_base()

    class XRLOOTrainer(BaseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            expected_beta = float(
                os.environ.get("TOMG_RLOO_EXPECTED_BETA", EXPECTED_TOMG_BETA)
            )
            assert_tomg_audit_hparams(
                self.num_generations,
                self.beta,
                expected_beta=expected_beta,
            )
            if not getattr(self, "use_vllm", False):
                raise ValueError(
                    "[RLOO] TOMG optimizer robustness requires use_vllm=true"
                )
            if (
                getattr(self, "multi_objective_aggregation", "sum_then_normalize")
                != "sum_then_normalize"
            ):
                raise ValueError(
                    "[RLOO] leave-one-out advantages require sum_then_normalize rewards"
                )
            scale_rewards = getattr(self, "scale_rewards", "none")
            if scale_rewards is True:
                scale_rewards = "group"
            elif scale_rewards is False:
                scale_rewards = "none"
            scale_rewards = str(scale_rewards).lower()
            if scale_rewards not in {"none", "group"}:
                raise ValueError(
                    "[RLOO] optimizer robustness supports scale_rewards=none|group; "
                    f"got {scale_rewards}"
                )
            self.scale_rewards = scale_rewards
            self.args.scale_rewards = scale_rewards
            scaling_note = (
                "raw"
                if scale_rewards == "none"
                else "divided by baseline group std (epsilon=1e-4)"
            )
            print(
                f"[XRLOOTrainer] advantage = r_i - mean(r_others), {scaling_note}; "
                f"num_generations={self.num_generations} beta={self.beta}",
                flush=True,
            )

        def _generate_and_score_completions(self, generation_batch):
            output = super()._generate_and_score_completions(generation_batch)
            advantages = output["advantages"]
            if advantages.dim() != 1:
                raise RuntimeError(
                    "[RLOO] expected sequence-level advantages with shape (B,)"
                )
            g = float(self.num_generations)
            output["advantages"] = advantages * (g / (g - 1.0))
            return output

        def _compute_loss(self, model, inputs):
            rollout_logps = _validate_rollout_logps(inputs, "RLOO")
            per_token_logps, entropies, mask = _common_forward(
                self, torch, model, inputs
            )

            advantages = inputs["advantages"]
            if advantages.dim() != 1:
                raise RuntimeError(
                    "[RLOO] expected sequence-level advantages with shape (B,)"
                )

            log_ratio = _masked_sequence_mean(per_token_logps - rollout_logps, mask)
            ratio = torch.exp(log_ratio)
            policy_loss = -(ratio * advantages)

            if self.beta != 0.0:
                ref_per_token_logps = inputs["ref_per_token_logps"]
                per_token_kl = (
                    torch.exp(ref_per_token_logps - per_token_logps)
                    - (ref_per_token_logps - per_token_logps)
                    - 1
                )
                kl_loss = _masked_sequence_mean(per_token_kl, mask)
            else:
                per_token_kl = None
                kl_loss = torch.zeros_like(policy_loss)

            mode = "train" if self.model.training else "eval"
            normalizer = (
                self.current_gradient_accumulation_steps if mode == "train" else 1.0
            )
            loss = (policy_loss + self.beta * kl_loss).mean() / normalizer

            mean_entropy = _masked_batch_mean(torch, entropies, mask)
            _append_metric(
                self,
                mode,
                "entropy",
                self.accelerator.gather(mean_entropy).nanmean().item(),
            )
            if per_token_kl is not None:
                mean_kl = _masked_batch_mean(torch, per_token_kl, mask)
                _append_metric(
                    self, mode, "kl", self.accelerator.gather(mean_kl).nanmean().item()
                )
            _append_metric(
                self,
                mode,
                "rloo/seq_ratio_mean",
                self.accelerator.gather(ratio.mean()).nanmean().item(),
            )
            return loss

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            if return_outputs:
                raise ValueError("XRLOOTrainer does not support returning outputs")
            return self._compute_loss(model, inputs)

    return XRLOOTrainer


def make_cispo_trainer_class():
    _, BaseTrainer = _load_torch_and_base()

    class XCISPOTrainer(BaseTrainer):
        _LOG_WHITELIST = set(getattr(BaseTrainer, "_LOG_WHITELIST", set())) | {
            "cispo_clip_ratio"
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            expected_beta = float(
                os.environ.get("TOMG_CISPO_EXPECTED_BETA", EXPECTED_TOMG_BETA)
            )
            assert_tomg_audit_hparams(
                self.num_generations,
                self.beta,
                expected_beta=expected_beta,
            )
            if not getattr(self, "use_vllm", False):
                raise ValueError(
                    "[CISPO] TOMG optimizer robustness requires use_vllm=true"
                )
            if str(getattr(self, "loss_type", "")).lower() != "cispo":
                raise ValueError(
                    f"[CISPO] requires loss_type=cispo; got {self.loss_type}"
                )
            if str(getattr(self, "importance_sampling_level", "")).lower() != "token":
                raise ValueError(
                    "[CISPO] requires token-level importance sampling; got "
                    f"{self.importance_sampling_level}"
                )
            if abs(float(getattr(self, "epsilon_high", 0.0)) - 5.0) > 1e-9:
                raise ValueError(
                    "[CISPO] requires epsilon_high=5.0; got "
                    f"{getattr(self, 'epsilon_high', None)}"
                )
            scale_rewards = getattr(self, "scale_rewards", "group")
            if scale_rewards is True:
                scale_rewards = "group"
            if str(scale_rewards).lower() != "group":
                raise ValueError(
                    f"[CISPO] requires baseline-aligned scale_rewards=group; got {scale_rewards}"
                )
            if not bool(
                getattr(self.args, "vllm_importance_sampling_correction", False)
            ):
                raise ValueError("[CISPO] requires vLLM importance-sampling correction")
            print(
                "[XCISPOTrainer] token ratio weight = "
                "min(exp(logp_new-logp_old), 5.0), detached before multiplying "
                f"advantage; num_generations={self.num_generations} beta={self.beta}",
                flush=True,
            )

        def _generate_and_score_completions(self, generation_batch):
            output = super()._generate_and_score_completions(generation_batch)
            if output.get("old_per_token_logps") is None:
                raise RuntimeError(
                    "[CISPO] old_per_token_logps missing from the rollout policy state"
                )
            if output.get("sampling_per_token_logps") is None:
                raise RuntimeError(
                    "[CISPO] sampling_per_token_logps missing; cannot audit vLLM correction"
                )
            return output

    return XCISPOTrainer


__all__ = [
    "EXPECTED_TOMG_BETA",
    "EXPECTED_TOMG_GROUP_SIZE",
    "assert_tomg_audit_hparams",
    "cispo_token_objective",
    "clipped_surrogate",
    "gspo_sequence_surrogate",
    "length_normalized_log_ratio",
    "make_gspo_trainer_class",
    "make_cispo_trainer_class",
    "make_rloo_trainer_class",
    "rloo_group_normalized_advantages",
    "rloo_leave_one_out_advantages",
]
