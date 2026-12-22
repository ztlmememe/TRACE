"""Train, generate and score a single TRACE benchmark cell."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parent
R = ROOT / ".runtime"
D = R / "data"
P = sys.executable
MUMO = {"bdp": "bbbp+drd2+plogp", "bdq": "bbbp+drd2+qed", "bpq": "bbbp+plogp+qed"}
TASKS = {
    "tomg": ["molopt", "structure"],
    "tdc": ["qed", "drd2", "logp"],
    "mumo": list(MUMO),
    "codon": ["all"],
    "rhea": ["all"],
}
PRESETS = {
    "tomg": {"trace": "site_motif_local_diff_v2", "answer": "legacy", "repo": "legacy"},
    "mumo": {"trace": "mumo_explanatory_v2", "answer": "smiles", "repo": "repo"},
    "tdc": {
        "trace": "tdc_explanatory_v2_compact",
        "answer": "tdc_smiles_v1",
        "repo": "tdc_redesign_v1",
    },
}
ORACLES = {
    "fpscores.pkl": (
        4170416,
        "24a4392f5c673e79c0446af3c4d8e458293b5fecaa244328e76741ead9d21dbf",
    ),
    "drd2_current.pkl": (
        6413411,
        "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532",
    ),
}


def check_oracles(download):
    base = Path(
        os.environ.get("TDC_ORACLE_DIR", ROOT / "data/tdc/raw/oracle")
    ).resolve()
    for file, (key, digest) in ORACLES.items():
        path = base / file
        if download and not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://dataverse.harvard.edu/api/access/datafile/{key}?format=original"
            data = subprocess.check_output(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "-fsSL",
                    "--retry",
                    "3",
                    url,
                ]
            )
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected oracle file: {file}")
            path.write_bytes(data)
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(
                f"Missing or incorrect {file}. Run python run.py oracles tdc"
            )
    return str(base)


def config(a):
    b, t, arm, stage = a.benchmark, a.task, a.arm, a.stage
    folder = ROOT / "configs" / b
    if b == "tomg":
        folder /= a.scale
    if stage == "sft":
        key = "sft-" + arm + ("-" + t if b == "mumo" and arm == "trace" else "")
    elif stage == "repo":
        key = "repo" + ("-" + t if b in ("tomg", "tdc") else "")
    elif stage == "grpo":
        key = "grpo-" + arm + ("-" + t if b in ("tomg", "tdc") else "")
    else:
        key = stage + "-" + t
    cfg = yaml.safe_load((folder / (key + ".yaml")).read_text())
    if b == "mumo" and stage != "sft":
        cfg["subtask_selection"] = MUMO[t]
    if (
        stage in ("cispo", "gspo", "rloo")
        and arm == "trace"
        and (t == "molopt" or stage == "cispo")
    ):
        cfg["learning_rate"] = 7.5e-6
    return cfg


def supervised(a):
    b, t, arm = a.benchmark, a.task, a.arm
    root = D / b / "train"
    if b == "mumo":
        if arm == "answer":
            return D / b / f"raw/TRAIN_multi_prop/IND_sft_train_data_{MUMO[t]}.json"
        return root / f"{t}.jsonl"
    if b == "tdc":
        return root / arm / f"{t}.jsonl"
    if b == "codon":
        return ROOT / "build/codon/train" / f"sft_{arm}.jsonl"
    return root / f"{arm}.jsonl"


def validate_split(b, out):
    for split in ("train", "dev", "test"):

        def rows(base):
            if split == "train":
                path = (
                    base
                    / "train"
                    / ("trace.jsonl" if base == D / "rhea" else "sft_trace.jsonl")
                )
                return [json.loads(l) for l in path.read_text().splitlines()]
            return json.loads((base / "eval" / (split + ".json")).read_text())

        got = rows(out)
        if b == "codon":
            ref = json.loads((D / b / "splits" / (split + ".json")).read_text())
            got = [
                {k: r[k] for k in ("source_idx", "source_split", "row_id")} for r in got
            ]
        else:
            ref = rows(D / b)
        if got != ref:
            raise ValueError(f"Mismatch in {b} {split}")
        print(f"{split}: verified {len(got)} rows")


def run(a):
    b, t, arm = a.benchmark, a.task, a.arm
    if a.action == "oracles":
        if b != "tdc":
            raise ValueError("Only TDC needs downloaded oracle files")
        print(check_oracles(True))
        return
    if not (R / ".generated").is_file():
        raise SystemExit("Run python prepare.py first")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("REPO_", "COT_", "SFT_", "EVAL_SAMPLE_", "PLAN_REPR", "MOLXML_")
        )
    }
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, [R, R / "src", R / "src/x_r1"])),
        WANDB_MODE="disabled",
        REPO_KEEP_GRADIENT_CHECKPOINTING="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def execute(*args):
        cmd = list(map(str, args))
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=R, env=env, check=True)

    if a.action == "build":
        out = ROOT / "build" / b
        if b in ("codon", "rhea"):
            folder = "codon_edit" if b == "codon" else "rhea_repair"
            extra = []
            if b == "codon":
                if not a.raw:
                    raise ValueError(
                        "Provide --raw with licensed train_samples.csv and eval.csv"
                    )
                extra = [
                    "--train_csv",
                    a.raw / "train_samples.csv",
                    "--eval_csv",
                    a.raw / "eval.csv",
                ]
                if not a.dry_run and not all(f.is_file() for f in extra[1::2]):
                    raise FileNotFoundError("Both local CSV files are required")
            execute(
                P,
                f"scripts/tasks/{folder}/build_dataset.py",
                "--output_root",
                out,
                *extra,
            )
            if not a.dry_run:
                validate_split(b, out)
        else:
            execute(
                P,
                "scripts/contracts/build.py",
                b,
                "--task",
                t,
                "--output",
                out / (t + ".jsonl"),
            )
        return
    if b == "tdc" and not a.dry_run:
        env["TDC_ORACLE_DIR"] = check_oracles(False)
    if b == "codon":
        env["REPO_CODON_ANSWER_FORMAT"] = "sparse_edit_v1"
    preset = PRESETS.get(b, {}).get(arm, f"{b}_{arm}_v1")
    if a.action == "train":
        cfg = config(a)
        dest = a.out
        if not a.dry_run:
            if dest.exists() and any(dest.iterdir()):
                raise FileExistsError(f"Choose an empty output directory: {dest}")
            dest.mkdir(parents=True, exist_ok=True)
        cfg["output_dir"] = str(dest)
        entry = a.stage
        if entry == "sft":
            cfg["sft_data_path"] = str(supervised(a))
        else:
            if entry != "repo":
                if not a.model:
                    raise ValueError("Provide --model pointing to the SFT checkpoint")
                if a.scale == "gemma" and (a.model / "adapter_config.json").is_file():
                    raise ValueError(
                        "Merge the SFT adapter with scripts/merge_lora.py before GRPO"
                    )
                cfg["model_name_or_path"] = str(a.model)
                cfg["variant"] = "pure" if b == "tomg" else b + "_pure"
            elif b == "tdc":
                entry = "grpo"
                cfg["variant"] = "tdc_pure"
            elif b == "mumo":
                cfg["variant"] = "mumo"
            if b == "tomg" and arm != "repo":
                env.update(
                    REPO_MOLOPT_TRAIN_CSV=str(D / b / f"grpo/{arm}/molopt.csv"),
                    REPO_STRUCTURE_TRAIN_JSON=str(D / b / f"grpo/{arm}/structure.json"),
                )
            if b == "mumo":
                env["REPO_MUMO_TRAIN_DIR"] = str(D / b / "raw/TRAIN_multi_prop")
            if b in ["tdc", "codon", "rhea"]:
                env[f"REPO_{b.upper()}_TRAIN_JSONL"] = str(supervised(a))
            if b == "rhea":
                with supervised(a).open() as f:
                    env["REPO_GRPO_SYSTEM"] = json.loads(next(f))["system"]
            elif entry != "repo":
                env["REPO_GRPO_SYSTEM_PRESET"] = preset
        if entry in ("gspo", "rloo", "cispo"):
            entry = "train_tomg_" + entry
        n = cfg.pop("num_processes", 2)
        if a.processes:
            n = a.processes
        recipe = dest / "recipe.yaml"
        if a.dry_run:
            print(yaml.safe_dump(cfg, sort_keys=False))
        else:
            recipe.write_text(yaml.safe_dump(cfg, sort_keys=False))
        execute(
            "accelerate",
            "launch",
            "--config_file",
            ROOT / "configs/zero2.yaml",
            "--num_processes",
            n,
            "--main_process_port",
            a.port,
            f"src/x_r1/{entry}.py",
            "--config",
            recipe,
        )
        return
    if not a.model:
        raise ValueError("Provide --model")
    for seed in a.seeds:
        out = a.out / f"seed_{seed}"
        if not a.dry_run:
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(out)
            out.mkdir(parents=True, exist_ok=True)
        if b == "tomg":
            if arm == "trace":
                env["COT_V2_EVAL"] = preset
            if arm == "answer" and a.stage == "sft":
                env.update(
                    SFT_EVAL_CONTRACT="1",
                    SFT_ALIGNED_PROMPT="1",
                    SFT_SYSTEM="You are working as an assistant of a chemist user. Follow the chemist's instruction and provide the final molecule as a SMILES string.",
                )
            group, subs = (
                ("MolOpt", ["LogP", "MR", "QED"])
                if t == "molopt"
                else ("MolEdit", ["AddComponent", "DelComponent", "SubComponent"])
            )
            target = out / a.model.name.replace("--", "_")
            for sub in subs:
                opts = [
                    "--task",
                    group,
                    "--subtask",
                    sub,
                    "--model_path",
                    a.model,
                    "--output_dir",
                    str(out) + "/",
                ]
                execute(
                    P,
                    "generate_predictions.py",
                    *opts,
                    "--seed",
                    seed,
                    "--temperature",
                    0.10,
                    "--top_p",
                    1.0,
                    "--max_tokens",
                    1024,
                )
                execute(P, "evaluate.py", *opts)
            execute(P, "scripts/per_sample_recompute.py", target, group, *subs)
            files = [
                target / "open_generation" / group / (s + "_raw.jsonl") for s in subs
            ]
        elif b in ("tdc", "mumo"):
            if b == "mumo":
                folder = "mumo_trace"
                opts = [
                    "--test_root",
                    D / "mumo/raw/TEST_multi_prop",
                    "--tasks",
                    MUMO[t],
                    "--system_preset",
                    preset,
                    "--max_new_tokens",
                    {"answer": 256, "trace": 768, "repo": 1024}[arm],
                ]
            else:
                folder = "tdc_pairmolgen"
                env["COT_V2_EVAL"] = preset
                opts = [
                    "--test_root",
                    D / b / "test",
                    "--train_root",
                    D / b / "train",
                    "--tasks",
                    t,
                    "--max_new_tokens",
                    512,
                ]
            execute(
                P,
                f"scripts/tasks/{folder}/eval/run_{b}_eval.py",
                "--ckpt",
                a.model,
                "--output_dir",
                out,
                "--seed",
                seed,
                *opts,
            )
            files = (
                sorted(out.rglob("predictions_*.jsonl"))
                if b == "mumo"
                else [out / f"predictions_{t}.json"]
            )
        else:
            folder = "codon_edit" if b == "codon" else "rhea_repair"
            base = ROOT / "build/codon" if b == "codon" else D / b
            execute(
                P,
                f"scripts/tasks/{folder}/eval/run_{b}_eval.py",
                "--model_path",
                a.model,
                "--data",
                base / f"eval/{a.split}.json",
                "--output_dir",
                out,
                "--system_preset",
                preset,
                "--max_new_tokens",
                2048 if b == "codon" else 1024,
                "--seed",
                seed,
            )
            continue
        if arm == "trace":
            if not files and not a.dry_run:
                raise FileNotFoundError("No prediction files")
            execute(
                P,
                f"scripts/consistency/kd_scan_{b}.py",
                *files,
                "--out",
                out / "ckd.json",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "eval", "build", "oracles"])
    p.add_argument("benchmark", choices=TASKS)
    p.add_argument(
        "--stage",
        default="grpo",
        choices=["sft", "grpo", "repo", "gspo", "rloo", "cispo"],
    )
    p.add_argument("--arm", choices=["trace", "answer", "repo"], default="trace")
    p.add_argument(
        "--scale", default="1.7b", choices=["1.7b", "4b", "8b", "gemma", "llama"]
    )
    p.add_argument("--task")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--processes", type=int)
    for option in ["out", "model", "raw"]:
        p.add_argument("--" + option, type=lambda value: Path(value).resolve())
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    b = a.benchmark
    if a.task is None and (
        b in ["rhea", "codon"]
        or (
            b == "tomg"
            and (a.action == "build" or (a.action == "train" and a.stage == "sft"))
        )
        or a.action == "oracles"
    ):
        a.task = "all"
    elif a.task not in TASKS[b]:
        p.error(f"Choose --task from {TASKS[b]}")
    if a.stage == "repo" or a.arm == "repo":
        a.stage = a.arm = "repo"
    if a.stage == "repo" and b in ["rhea", "codon"]:
        p.error("This benchmark has no RePO arm")
    if b != "tomg" and a.scale != "1.7b":
        p.error("Additional scales apply to TOMG only")
    if a.stage in ("gspo", "cispo", "rloo") and (b != "tomg" or a.scale != "1.7b"):
        p.error("Optimizer runs use TOMG 1.7B")
    if a.action in ["train", "eval"] and not a.out:
        p.error("--out is required")
    if a.split == "dev" and b not in ["rhea", "codon"]:
        p.error("No development split")
    run(a)


if __name__ == "__main__":
    main()
