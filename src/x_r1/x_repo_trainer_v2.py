from __future__ import annotations

import re

import torch
from rdkit import Chem
from trl.trainer.utils import selective_log_softmax

from x_grpo_trainer import XGRPOTrainer


def replace_smile(text, solution):
    answer_pattern = r"(<answer>)(.*?)(</answer>)"
    match = re.search(answer_pattern, text, re.DOTALL)
    if match:
        smile = match.group(2).strip()
        try:
            mol = Chem.MolFromSmiles(smile)
            if mol is not None:
                return re.sub(
                    answer_pattern, rf"\1{solution}\3", text, count=1, flags=re.DOTALL
                )
        except Exception:
            pass

    smile_tag_pattern = r"(<smile>)(.*?)(</smile>)"
    match = re.search(smile_tag_pattern, text, re.DOTALL)
    if match:
        smile = match.group(2).strip()
        try:
            mol = Chem.MolFromSmiles(smile)
            if mol is not None:
                return re.sub(
                    smile_tag_pattern,
                    rf"\1{solution}\3",
                    text,
                    count=1,
                    flags=re.DOTALL,
                )
        except Exception:
            pass

    smiles_prefix_pattern = r"(SMILES?:\s*)([A-Za-z0-9@\[\]\(\)\\.=#\-\+]+)"
    match = re.search(smiles_prefix_pattern, text, re.IGNORECASE)
    if match:
        smile = match.group(2).strip()
        try:
            mol = Chem.MolFromSmiles(smile)
            if mol is not None:
                return re.sub(
                    smiles_prefix_pattern,
                    rf"\1{solution}",
                    text,
                    count=1,
                    flags=re.IGNORECASE,
                )
        except Exception:
            pass

    common_words = {
        "think",
        "answer",
        "molecule",
        "modify",
        "optimize",
        "increase",
        "decrease",
        "value",
        "please",
        "smiles",
        "structure",
        "similar",
        "drug-like",
        "maintaining",
    }
    smiles_pattern = r"([A-Za-z0-9@\[\]\(\)\\.=#\-\+]{5,})"
    for match in re.finditer(smiles_pattern, text):
        potential_smile = match.group(1)
        if potential_smile.lower() in common_words:
            continue
        if not re.search(
            r"[CNOPS]|Cl|Br|Fe|Si|Al|Ca|Mg|Na|Li|He|Ne|Ar|Kr|Xe|Rn", potential_smile
        ):
            continue
        try:
            mol = Chem.MolFromSmiles(potential_smile)
            if mol is not None and Chem.MolToSmiles(mol) == potential_smile:
                return re.sub(re.escape(potential_smile), solution, text, count=1)
        except Exception:
            continue
    return text


def replace_molxml_answer(text, solution):
    solution = str(solution or "").strip()
    if not solution:
        return text
    answer_pattern = r"(<answer>)(.*?)(</answer>)"
    if re.search(answer_pattern, text, flags=re.DOTALL):
        return re.sub(
            answer_pattern,
            lambda m: f"{m.group(1)}{solution}{m.group(3)}",
            text,
            count=1,
            flags=re.DOTALL,
        )
    mol_pattern = r"<molecule>.*?</molecule>"
    if re.search(mol_pattern, text, flags=re.DOTALL):
        return re.sub(mol_pattern, solution, text, count=1, flags=re.DOTALL)
    stripped = str(text or "").rstrip()
    if stripped:
        return f"{stripped}\n<answer>{solution}</answer>"
    return f"<answer>{solution}</answer>"


class XRePOTrainerV2(XGRPOTrainer):
    def __init__(
        self,
        *args,
        repo_s_loss_weight: float = 1.0,
        repo_variant: str = "smiles",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.repo_s_loss_weight = float(repo_s_loss_weight or 0.0)
        self.repo_variant = repo_variant
        print(
            f"[XRePOTrainerV2] trl0.27 RePO: s_loss_weight={self.repo_s_loss_weight} "
            f"variant={self.repo_variant} (weight=0 => plain GRPO)",
            flush=True,
        )

    def _repo_solution_logps(self, model, input_ids, attention_mask, logits_to_keep):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep + 1,
        ).logits
        logits = logits[:, :-1, :]
        logits = logits[:, -logits_to_keep:].float()
        ids = input_ids[:, -logits_to_keep:]
        return selective_log_softmax(logits, ids)

    def _generate_and_score_completions(self, generation_batch):
        output = super()._generate_and_score_completions(generation_batch)
        if not self.repo_s_loss_weight:
            return output
        comp_ids = output["completion_ids"]
        device = comp_ids.device
        B = comp_ids.size(0)
        gb = list(generation_batch)
        if len(gb) != B:
            raise RuntimeError(
                f"[XRePOTrainerV2] generation_batch len {len(gb)} != B {B}; "
                f"per-row solution alignment broken"
            )
        sols = [str(gb[i].get("solution", "")) for i in range(B)]
        tok = getattr(self.processing_class, "tokenizer", self.processing_class)
        try:
            comp_text = tok.batch_decode(comp_ids, skip_special_tokens=True)
            if self.repo_variant == "molxml":
                sol_text = [
                    replace_molxml_answer(t, s) for t, s in zip(comp_text, sols)
                ]
            else:
                sol_text = [replace_smile(t, s) for t, s in zip(comp_text, sols)]
            positions = []
            for t, s in zip(sol_text, sols):
                st = t.find(s) if s else -1
                positions.append((st, st + len(s)) if st != -1 else (0, 0))
            enc = tok(
                sol_text,
                return_tensors="pt",
                padding=True,
                padding_side="right",
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offs = enc.pop("offset_mapping")
            bsz, slen = offs.shape[:2]
            smask = torch.zeros((bsz, slen), dtype=torch.long)
            for i in range(bsz):
                sc, ec = positions[i]
                if ec <= sc:
                    continue
                row = offs[i].tolist()
                for j in range(slen):
                    s0, e0 = row[j]
                    if (s0, e0) != (0, 0) and s0 < ec and e0 > sc:
                        smask[i][j] = 1
            output["solution_ids"] = enc["input_ids"].to(device)
            output["solution_mask"] = smask.to(device)
        except Exception as e:
            import traceback as _tb

            print(
                f"[XRePOTrainerV2] solution-prep failed ({e!r}); s_loss=0 this step\n"
                f"{_tb.format_exc()}",
                flush=True,
            )
            output.pop("solution_ids", None)
            output.pop("solution_mask", None)
        return output

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        base = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        if not self.repo_s_loss_weight or "solution_ids" not in inputs:
            return base
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        solution_ids, solution_mask = inputs["solution_ids"], inputs["solution_mask"]
        if solution_ids.size(0) != prompt_ids.size(0):
            print(
                f"[XRePOTrainerV2] batch mismatch solution={solution_ids.size(0)} "
                f"prompt={prompt_ids.size(0)} -> skip s_loss this step "
                f"(trl0.27 did not slice added keys; needs a prepare hook)",
                flush=True,
            )
            return base
        input_ids = torch.cat([prompt_ids, solution_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, torch.ones_like(solution_mask)], dim=1)
        s_logps = self._repo_solution_logps(
            model, input_ids, attention_mask, solution_ids.size(1)
        )
        smask = solution_mask.to(s_logps.dtype)
        s_loss = -(s_logps * smask).sum() / (smask.sum() + 1e-4)
        try:
            mode = "train" if self.model.training else "eval"
            self._metrics[mode]["s_loss"].append(float(s_loss.detach().item()))
        except Exception:
            pass
        return base + self.repo_s_loss_weight * s_loss
