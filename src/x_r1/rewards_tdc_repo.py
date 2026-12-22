from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)

_TDC = Path(__file__).resolve().parents[2] / "scripts" / "tasks" / "tdc_pairmolgen"
if str(_TDC) not in sys.path:
    sys.path.insert(0, str(_TDC))

_MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_VALID_TASKS = ("drd2", "qed", "logp")

TDC_PROPERTY_DELTA_SCALE = {
    "qed": 0.1603,
    "drd2": 0.7860,
    "logp": 3.6501,
}


def get_tdc_repo_optimization_reward(
    task: str | None = None,
    similarity_weight: float = 0.3,
    property_weight: float = 0.7,
    min_similarity: float = 0.1,
    extract_pattern: str = r"<answer>(.*?)</answer>",
):
    from analyzer_tdc import oracle_value

    answer_re = re.compile(extract_pattern, re.S | re.I)
    _lenient = os.environ.get("TDC_LENIENT_EXTRACT", "0") == "1"
    _bt_re = re.compile(r"`([^`\n]+)`")
    _pfx_re = re.compile(
        r"(?:final answer|smiles|answer)\s*:?\s*`?\s*([A-Za-z0-9@\[\]\(\)\\.=#\-\+/%]+)",
        re.I,
    )
    _tok_re = re.compile(r"([A-Za-z0-9@\[\]\(\)\\.=#\-\+/%]{6,})")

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
            DataStructs.TanimotoSimilarity(
                _MG.GetFingerprint(ma), _MG.GetFingerprint(mb)
            )
        )

    def _text(x):
        if isinstance(x, str):
            return x
        if isinstance(x, list):
            return _text(x[-1]) if x else ""
        if isinstance(x, dict):
            return str(x.get("content", ""))
        return "" if x is None else str(x)

    _IN_RE = re.compile(r"Input molecule \(SMILES\):\s*(.+?)\s*$", re.M)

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
        m = _IN_RE.search(ptext)
        return m.group(1).strip() if m else ""

    def _answer(comp_text, s_in=""):
        txt = comp_text or ""
        m = answer_re.search(txt)
        if m and (m.group(1) or "").strip():
            c = m.group(1).strip().split()[0]
            if _mol(c) is not None:
                return c
        if not _lenient:
            return ""
        _smin = _mol(s_in)
        _floor = max(6, int(0.5 * _smin.GetNumHeavyAtoms())) if _smin is not None else 6

        def _ok(c):
            mm = _mol(c)
            return mm is not None and "." not in c and mm.GetNumHeavyAtoms() >= _floor

        for b in _bt_re.findall(txt):
            c = b.strip().split()[0] if b.strip() else ""
            if c and _ok(c):
                return c
        mm = _pfx_re.search(txt)
        if mm and _ok(mm.group(1).strip()):
            return mm.group(1).strip()
        tail = txt.split("</think>")[-1]
        last = ""
        for tok in _tok_re.findall(tail):
            if _ok(tok):
                last = tok
        return last

    def _task_for(idx, task_kw):
        t = (
            task
            if task is not None
            else (
                (task_kw[idx] if isinstance(task_kw, list) else task_kw)
                if task_kw is not None
                else None
            )
        )
        return str(t or "").lower()

    def _improvement(prop_gen, prop_src, t):
        raw = prop_gen - prop_src
        scale = TDC_PROPERTY_DELTA_SCALE.get(t, 1.0) or 1.0
        normalized = raw / scale
        clipped = max(-1.0, min(1.0, normalized))
        return clipped, raw, normalized

    def tdc_repo_optimization_reward(
        completions, prompts=None, original_mol=None, task=None, **kwargs
    ):
        n = len(completions)
        rewards = []
        stat = {
            "valid": 0,
            "no_op": 0,
            "improved": 0,
            "oracle_fail": 0,
            "answer_missing": 0,
            "sim_floor_reject": 0,
            "clipped": 0,
        }
        sims, imps = [], []
        for i in range(n):
            comp = _text(completions[i])
            s_in = _s_in(i, original_mol, prompts)
            ans = _answer(comp, s_in)
            t = _task_for(i, task)
            if t not in _VALID_TASKS:
                stat["oracle_fail"] += 1
                rewards.append(0.0)
                continue
            if not ans:
                stat["answer_missing"] += 1
                rewards.append(0.0)
                continue
            mo = _mol(ans)
            if mo is None or "." in ans:
                rewards.append(0.0)
                continue
            stat["valid"] += 1

            sim = _sim(s_in, ans)
            if sim < min_similarity:
                stat["sim_floor_reject"] += 1
                rewards.append(0.0)
                continue

            try:
                src_val = oracle_value(t, _canon(s_in))
                gen_val = oracle_value(t, _canon(ans))
            except Exception as e:
                stat["oracle_fail"] += 1
                logger.warning(f"[tdc_repo_reward:{t}] oracle raised: {e}")
                rewards.append(0.0)
                continue

            imp, raw, norm = _improvement(gen_val, src_val, t)
            if abs(norm) > 1.0:
                stat["clipped"] += 1
            if raw > 0:
                stat["improved"] += 1

            is_noop = _canon(ans) == _canon(s_in)
            if is_noop:
                stat["no_op"] += 1
            if is_noop and abs(imp) < 1e-3:
                rewards.append(0.0)
                continue

            rewards.append(similarity_weight * sim + property_weight * imp)
            sims.append(sim)
            imps.append(imp)

        d = max(1, n)
        logger.info(
            f"[tdc_repo_reward:{task or 'persample'}] n={n} "
            f"valid={stat['valid'] / d:.2f} improved={stat['improved'] / d:.2f} "
            f"no_op={stat['no_op'] / d:.2f} sim_floor_reject={stat['sim_floor_reject'] / d:.2f} "
            f"oracle_fail={stat['oracle_fail'] / d:.2f} "
            f"answer_missing={stat['answer_missing'] / d:.2f} clipped={stat['clipped'] / d:.2f} "
            f"mean_sim={(sum(sims) / len(sims)) if sims else 0.0:.3f} "
            f"mean_imp={(sum(imps) / len(imps)) if imps else 0.0:+.3f} "
            f"mean_R={sum(rewards) / d:+.3f}"
        )
        return rewards

    tdc_repo_optimization_reward.__name__ = (
        f"tdc_repo_{task}" if task else "tdc_repo_optimization"
    )
    return tdc_repo_optimization_reward
