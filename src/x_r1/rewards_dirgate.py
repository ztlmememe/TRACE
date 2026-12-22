from __future__ import annotations

import re


def get_dirgated_optimization_reward(
    alpha: float = 0.3,
    min_similarity: float = 0.1,
    extract_pattern: str = r"<answer>(.*?)</answer>",
):
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import Descriptors
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as e:
        raise ImportError("RDKit required for molopt_dirgate reward.") from e

    MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def _mol(s):
        try:
            return Chem.MolFromSmiles(s) if s else None
        except Exception:
            return None

    def _canon(s):
        m = _mol(s)
        return Chem.MolToSmiles(m, canonical=True) if m is not None else None

    def _sim(a, b):
        ma, mb = _mol(a), _mol(b)
        if ma is None or mb is None:
            return 0.0
        return float(
            DataStructs.TanimotoSimilarity(MG.GetFingerprint(ma), MG.GetFingerprint(mb))
        )

    def _prop(mol, name):
        n = (name or "logp").lower()
        if n == "logp":
            return Descriptors.MolLogP(mol)
        if n == "qed":
            return Descriptors.qed(mol)
        if n == "mr":
            return Descriptors.MolMR(mol)
        if n == "tpsa":
            return Descriptors.TPSA(mol)
        return Descriptors.MolLogP(mol)

    def _text(x):
        if x is None:
            return ""
        if isinstance(x, str):
            return x
        if isinstance(x, list):
            return _text(x[-1]) if x else ""
        if isinstance(x, dict):
            return str(x.get("content", ""))
        return str(x)

    _SMI = r"([A-Za-z0-9@\[\]\(\)\\.=#\-\+/%]+)"
    _SIN = [
        re.compile(r"\(SMILES\)\s*:\s*" + _SMI, re.I),
        re.compile(r"molecule\s*:\s*" + _SMI, re.I),
        re.compile(r"SMILES\s*:\s*" + _SMI, re.I),
    ]

    def _s_in(idx, original_mol, prompts):
        if original_mol is not None:
            v = original_mol[idx] if isinstance(original_mol, list) else original_mol
            if v:
                return str(v)
        ptext = (
            _text(prompts[idx])
            if isinstance(prompts, list) and idx < len(prompts)
            else _text(prompts)
        )
        for pat in _SIN:
            m = pat.search(ptext)
            if m:
                return m.group(1).strip()
        return ""

    def _direction(ptext):
        s = ptext.lower()
        if any(w in s for w in ("lower", "decrease", "reduce", "minimi")):
            return "decrease"
        return "increase"

    def _property_name(ptext):
        s = ptext.lower()
        if "qed" in s or "drug-like" in s:
            return "qed"
        if "mr" in s or "molar refractivity" in s:
            return "mr"
        if "tpsa" in s or "polar surface" in s:
            return "tpsa"
        return "logp"

    def _extract(text):
        m = re.search(extract_pattern, text, re.DOTALL)
        cands = [m.group(1).strip()] if m else []
        m2 = re.search(r"<smile>(.*?)</smile>", text, re.DOTALL)
        if m2:
            cands.append(m2.group(1).strip())
        stripped = (text or "").strip()
        if stripped:
            cands.append(stripped)
            toks = stripped.split()
            if toks:
                cands.append(toks[-1])
        for c in cands:
            if _mol(c) is not None:
                return c
        return ""

    def _log_wandb(stats):
        try:
            import wandb

            if wandb.run is not None:
                wandb.log({f"reward_stats/{k}": v for k, v in stats.items()})
        except Exception:
            pass

    def dirgated_reward(completions, prompts=None, original_mol=None, **kwargs):
        rewards = []
        n = max(len(completions), 1)
        agg = {
            "dirgate_reward_mean": 0.0,
            "dirgate_success_rate": 0.0,
            "dirgate_sim_mean": 0.0,
            "dirgate_wrongdir_rate": 0.0,
        }
        for i, comp in enumerate(completions):
            ctext = _text(comp)
            ptext = (
                _text(prompts[i])
                if isinstance(prompts, list) and i < len(prompts)
                else _text(prompts)
            )
            s_in = _s_in(i, original_mol, prompts)
            s_out = _extract(ctext)
            mi, mo = _mol(s_in), _mol(s_out)
            if mi is None or mo is None:
                rewards.append(0.0)
                continue
            direction = _direction(ptext)
            prop = _property_name(ptext)
            try:
                pi, po = _prop(mi, prop), _prop(mo, prop)
            except Exception:
                rewards.append(0.0)
                continue
            signed = (po - pi) if direction == "increase" else (pi - po)
            sim = _sim(s_in, s_out)
            same = _canon(s_in) == _canon(s_out)
            success = (not same) and (signed > 0.0) and (sim >= min_similarity)
            r = (1.0 + alpha * sim) if success else 0.0
            rewards.append(float(r))
            agg["dirgate_reward_mean"] += r
            agg["dirgate_success_rate"] += 1.0 if success else 0.0
            agg["dirgate_sim_mean"] += sim
            agg["dirgate_wrongdir_rate"] += 1.0 if (not same and signed <= 0.0) else 0.0
        for k in agg:
            agg[k] /= n
        _log_wandb(agg)
        print(
            f"[molopt_dirgate alpha={alpha}] n={n} reward={agg['dirgate_reward_mean']:.3f} "
            f"SR={agg['dirgate_success_rate']:.3f} sim={agg['dirgate_sim_mean']:.3f} "
            f"wrongdir={agg['dirgate_wrongdir_rate']:.3f}"
        )
        return rewards

    return dirgated_reward
