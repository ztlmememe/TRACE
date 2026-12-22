from __future__ import annotations

import grpo
from optimizer_robustness_trainers import make_gspo_trainer_class


grpo.XGRPOTrainer = make_gspo_trainer_class()


if __name__ == "__main__":
    grpo.run("default")
