import os, sys, json
import numpy as np
import pandas as pd
from dataset_utils.evaluation import calculate_similarity, mol_prop
from evaluate import is_same_molecule, mol_edit_scaffold_gate

MOLOPT = ["LogP", "MR", "QED"]
STRUCT = ["AddComponent", "DelComponent", "SubComponent"]
BENCH_TEST = "./data/benchmarks/open_generation"


def _read_summary(dirpath, group, sub):
    f = f"{dirpath}/open_generation/{group}/{sub}_summary.csv"
    if not os.path.exists(f):
        return None
    row = pd.read_csv(f).iloc[0].to_dict()
    sr = row.get("success_rate")
    sim = row.get("similarity", row.get("average_similarity"))
    n = row.get("total_molecules")
    return float(sr), float(sim), int(n)


def molopt_cell(dirpath, sub):
    f = f"{dirpath}/open_generation/MolOpt/{sub}_detailed_results.csv"
    df = pd.read_csv(f)
    saved = _read_summary(dirpath, "MolOpt", sub)
    n_total = saved[2] if saved else len(df)
    succ = pd.to_numeric(df["success"], errors="coerce").fillna(0).values.astype(float)
    sim = (
        pd.to_numeric(df["similarity"], errors="coerce").fillna(0).values.astype(float)
    )
    valid = df["validity"].astype(str).str.lower().isin(["true", "1", "1.0"]).values
    per_sample = float(np.sum(succ * sim) / n_total)
    SR = float(succ.sum() / n_total)
    sim_valid = float(sim[valid].mean()) if valid.sum() > 0 else 0.0
    pom = SR * sim_valid
    val = ""
    if saved:
        val = f"[chk SR {SR:.4f} vs {saved[0]:.4f} | sim {sim_valid:.4f} vs {saved[1]:.4f}]"
    return dict(
        sub=sub, SR=SR, sim_valid=sim_valid, pom=pom, per_sample=per_sample, chk=val
    )


def struct_cell(dirpath, sub):
    out_f = f"{dirpath}/open_generation/MolEdit/{sub}.csv"
    test_f = f"{BENCH_TEST}/MolEdit/{sub}/test.csv"
    tgt = pd.read_csv(out_f)
    data = pd.read_csv(test_f)
    outputs = tgt["outputs"].tolist()
    N = len(data)
    assert len(outputs) == N, f"{sub}: outputs {len(outputs)} != test {N}"
    succ = np.zeros(N)
    sim = np.zeros(N)
    valid = np.zeros(N, bool)

    def norm(g):
        return "benzene_ring" if g == "benzene ring" else g

    for idx in range(N):
        raw = data["molecule"][idx]
        out = outputs[idx]
        if not mol_prop(out, "validity"):
            continue
        valid[idx] = True
        sim[idx] = calculate_similarity(raw, out)
        unchanged = is_same_molecule(raw, out)
        ok, _ = mol_edit_scaffold_gate(raw, out)
        good = False
        if sub == "AddComponent":
            g = norm(data["added_group"][idx])
            good = (
                (not unchanged)
                and ok
                and mol_prop(out, "num_" + g) == mol_prop(raw, "num_" + g) + 1
            )
        elif sub == "DelComponent":
            g = norm(data["removed_group"][idx])
            good = (
                (not unchanged)
                and ok
                and mol_prop(out, "num_" + g) == mol_prop(raw, "num_" + g) - 1
            )
        else:
            ag = norm(data["added_group"][idx])
            rg = norm(data["removed_group"][idx])
            good = (
                (not unchanged)
                and ok
                and mol_prop(out, "num_" + rg) == mol_prop(raw, "num_" + rg) - 1
                and mol_prop(out, "num_" + ag) == mol_prop(raw, "num_" + ag) + 1
            )
        succ[idx] = 1.0 if good else 0.0
    per_sample = float(np.sum(succ * sim) / N)
    SR = float(succ.sum() / N)
    sim_valid = float(sim[valid].mean()) if valid.sum() > 0 else 0.0
    pom = SR * sim_valid
    saved = _read_summary(dirpath, "MolEdit", sub)
    chk = ""
    if saved:
        chk = f"[chk SR {SR:.4f} vs {saved[0]:.4f} | sim {sim_valid:.4f} vs {saved[1]:.4f}]"
    return dict(
        sub=sub, SR=SR, sim_valid=sim_valid, pom=pom, per_sample=per_sample, chk=chk
    )


if __name__ == "__main__":
    directory, group, *tasks = sys.argv[1:]
    score = molopt_cell if group == "MolOpt" else struct_cell
    metrics = {}
    for task in tasks:
        values = score(directory, task)
        metrics[task] = {
            "SR": values["SR"],
            "Sim": values["sim_valid"],
            "SRxSim": values["per_sample"],
        }
    output = json.dumps(metrics, indent=2)
    print(output)
    with open(os.path.join(directory, group + "_metrics.json"), "w") as handle:
        handle.write(output + "\n")
