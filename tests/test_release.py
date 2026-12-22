"""CPU regression tests for the prepared checkout."""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / ".runtime"
sys.path[:0] = [str(p) for p in (ROOT, R, R / "src", R / "src/x_r1")]
from prompt_groups import per_prompt
from run import TASKS, config, supervised


class TestRelease(unittest.TestCase):
    def test_groups(self):
        @per_prompt
        def score(prompts, completions, offset):
            return [prompts[0] + c + n for c, n in zip(completions, offset)]

        self.assertEqual(
            score(prompts=[3, 3, 9, 4, 3], completions=[1] * 5, offset=list(range(5))),
            [4, 5, 12, 8, 8],
        )

    def test_recipes(self):
        for b, tasks in TASKS.items():
            for scale in (
                ["1.7b", "4b", "8b", "gemma", "llama"] if b == "tomg" else ["1.7b"]
            ):
                for t in tasks:
                    for arm in ["answer", "trace", "repo"]:
                        if b in ("codon", "rhea") and arm == "repo":
                            continue
                        for stage in ["repo"] if arm == "repo" else ["sft", "grpo"]:
                            a = SimpleNamespace(
                                benchmark=b, task=t, scale=scale, arm=arm, stage=stage
                            )
                            recipe = config(a)
                            self.assertFalse(recipe["push_to_hub"])
                            if b != "codon" and stage == "sft":
                                self.assertTrue(supervised(a).is_file())
                            if b == "mumo" and stage == "grpo":
                                self.assertEqual(
                                    recipe["max_completion_length"],
                                    768 if arm == "trace" else 256,
                                )

    def test_tomg_alignment(self):
        files = sorted((R / "data/tomg/train").glob("*.jsonl"))
        self.assertEqual(len(files), 4)
        rows = [
            {json.loads(x)["row_id"] for x in p.read_text().splitlines()} for p in files
        ]
        self.assertEqual(len(rows[0]), 2992)
        for ids in rows[1:]:
            self.assertEqual(ids, rows[0])

    def test_rhea_target(self):
        import sft

        path = R / "data/rhea/train/trace.jsonl"
        rows = sft._load_records(SimpleNamespace(sft_data_path=str(path)))
        expected = [
            json.loads(line)["completion"] for line in path.read_text().splitlines()
        ]
        self.assertEqual([x["output"] for x in rows], expected)
        self.assertTrue(all("<think>" in s for s in expected))

    def test_structure_fields(self):
        from rewards import get_molecular_structure_reward

        score = get_molecular_structure_reward(
            extract_pattern=r"<answer>(.*?)</answer>"
        )
        rows = json.loads((R / "data/structural_opt_light.json").read_text())[:20]
        cols = {
            k: [r[k] for r in rows]
            for k in ("molecule", "added_group", "removed_group")
        }
        answers = [[{"content": "<answer>" + r["output"] + "</answer>"}] for r in rows]
        actual = score(completions=answers, **cols)
        cols["original_mol"] = cols.pop("molecule")
        self.assertEqual(actual, score(completions=answers, **cols))
        self.assertGreater(max(actual), 0)

    def test_extraction_count(self):
        import generate_predictions as gen

        class Engine:
            def __init__(self, **kwargs):
                pass

            def get_tokenizer(self):
                return SimpleNamespace(
                    chat_template="example",
                    apply_chat_template=lambda *a, **kw: "prompt",
                )

            def generate(self, prompts, *args, **kwargs):
                return [
                    SimpleNamespace(
                        outputs=[SimpleNamespace(text="<answer>CCO</answer>")]
                    )
                    for _ in prompts
                ]

        previous = Path.cwd()
        try:
            os.chdir(R)
            with (
                patch.object(gen, "LLM", Engine),
                patch.object(gen, "SamplingParams", SimpleNamespace),
                patch.dict(
                    os.environ,
                    {"EVAL_SAMPLE_N": "3", "COT_V2_EVAL": "site_motif_local_diff_v2"},
                ),
                tempfile.TemporaryDirectory() as temp,
            ):
                for group, sub in [("MolOpt", "QED"), ("MolEdit", "AddComponent")]:
                    gen.generate_predictions(
                        "example", "open_generation", group, sub, temp + "/", seed=42
                    )
                    out = Path(temp) / "example/open_generation" / group
                    self.assertEqual(
                        len((out / f"{sub}_raw.jsonl").read_text().splitlines()), 3
                    )
                    with (out / f"{sub}.csv").open() as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 3)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
