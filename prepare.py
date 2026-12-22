"""Build a local working tree from pinned upstream files and the TRACE changes."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
REV = "af29592875d8c834884d53bc601a6eb4c83a631b"
DATA_REV = "b11eb43d47176269bacda4e3c6a4fe1d52f29770"
UPSTREAM = "https://github.com/tmlr-group/RePO.git"


def assemble(upstream, data):
    target = ROOT / ".runtime"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        if upstream is None:
            upstream = tmp / "upstream"
            subprocess.run(
                ["git", "clone", "--no-checkout", UPSTREAM, str(upstream)], check=True
            )
        tree = tmp / "runtime"
        tree.mkdir()
        patches = sorted((ROOT / "patches").rglob("*.patch"))
        names = [str(p.relative_to(ROOT / "patches"))[:-6] for p in patches]
        names += [
            "src/x_r1/__init__.py",
            "dataset_utils/evaluation.py",
            "multiprop_utils/proper_utils.py",
            "multiprop_utils/clf_py36.pkl",
            "multiprop_utils/fpscores.pkl.gz",
        ]
        names += [
            "src/x_r1/utils/" + s + ".py"
            for s in ["__init__", "callbacks", "evaluation", "hub"]
        ]
        for name in sorted(set(names)):
            f = tree / name
            f.parent.mkdir(exist_ok=True, parents=True)
            with f.open("wb") as out:
                subprocess.run(
                    ["git", "-C", str(upstream), "show", REV + ":" + name],
                    stdout=out,
                    check=True,
                )
        for patch in patches:
            subprocess.run(
                ["patch", "--fuzz=0", "--batch", "-s", "-p1", "-i", str(patch)],
                cwd=tree,
                check=True,
            )
        for folder in ["src", "scripts", "multiprop_utils"]:
            for file in (ROOT / folder).rglob("*.py"):
                dst = tree / file.relative_to(ROOT)
                dst.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(file, dst)
        for f in tree.rglob("*.py"):
            compile(f.read_text(), str(f), "exec")
        for rel, source in {
            "benchmarks/open_generation": "tomg/test",
            "OpenMolIns": "tomg/raw/OpenMolIns",
            "structural_opt_light.json": "tomg/raw/structural_opt_light.json",
            "TRAIN_multi_prop": "mumo/raw/TRAIN_multi_prop",
            "TEST_multi_prop": "mumo/raw/TEST_multi_prop",
            **{task: task for task in ["tomg", "mumo", "tdc", "codon", "rhea"]},
        }.items():
            path = tree / "data" / rel
            path.parent.mkdir(exist_ok=True, parents=True)
            path.symlink_to(data / source)
        if target.exists():
            if not (target / ".generated").is_file():
                raise RuntimeError(f"Unrecognized directory: {target}")
            target.rename(tmp / "old")
        (tree / ".generated").write_text(REV + "\n")
        tree.rename(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream",
        type=Path,
        help="Existing RePO Git checkout containing the pinned revision",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.offline:
        from huggingface_hub import snapshot_download

        snapshot_download(
            "tianle233/TRACE",
            repo_type="dataset",
            revision=DATA_REV,
            local_dir=args.data,
        )
    if args.offline and args.upstream is None:
        parser.error("--offline requires --upstream")
    assemble(args.upstream, args.data.resolve())


if __name__ == "__main__":
    main()
