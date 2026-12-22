from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFMCS, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_REPO_SRC = _HERE.parents[2] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from spec import (
    DIFF_GROUPS,
    DRD2_PHARMACOPHORE_SMARTS,
    HOP_MCS_DECORATION_MIN,
    HOP_MCS_HOP_MAX,
    MAGNITUDE_BINS,
    ORACLE_DIR,
    ORACLE_NAME,
    QED_COMPONENTS,
    TdcPairFacts,
)

from x_r1.dsl.groups import GROUP_REGISTRY

_MFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_GROUP_QUERIES = {
    g: Chem.MolFromSmarts(GROUP_REGISTRY[g].count_smarts)
    for g in DIFF_GROUPS
    if g in GROUP_REGISTRY
}
_PHARM_QUERIES = {
    name: Chem.MolFromSmarts(smarts)
    for name, smarts in DRD2_PHARMACOPHORE_SMARTS.items()
}


@lru_cache(maxsize=1)
def _drd2_oracle():
    from tdc import Oracle

    cwd = os.getcwd()
    try:
        os.chdir(Path(ORACLE_DIR).parent)
        orc = Oracle(name="DRD2")
        orc("CCO")
    finally:
        os.chdir(cwd)
    return orc


@lru_cache(maxsize=1)
def _penalized_logp_fn():
    from tdc.chem_utils import penalized_logp

    return penalized_logp


def oracle_value(task: str, canon_smiles: str) -> float:
    from oracle_local import oracle_value as _local_oracle

    return _local_oracle(task, canon_smiles)


def oracle_version(task: str) -> str:
    import rdkit

    if task == "qed":
        return f"rdkit-{rdkit.__version__}"
    if task == "logp":
        try:
            import tdc

            tv = getattr(tdc, "__version__", "unknown")
        except Exception:
            tv = "unknown"
        return f"tdc-{tv}+rdkit-{rdkit.__version__}"
    if task == "drd2":
        import hashlib

        pkl = Path(ORACLE_DIR) / "drd2_current.pkl"
        h = (
            hashlib.sha256(pkl.read_bytes()).hexdigest()[:16]
            if pkl.exists()
            else "missing"
        )
        return f"drd2_current.pkl@{h}"
    raise ValueError(task)


def canonical(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi or "")
    return Chem.MolToSmiles(m) if m is not None else None


def _formal_charge(m: Chem.Mol) -> int:
    return sum(a.GetFormalCharge() for a in m.GetAtoms())


def _murcko(m: Chem.Mol) -> str | None:
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return None


def _count_groups(m: Chem.Mol) -> dict[str, int]:
    return {
        g: len(m.GetSubstructMatches(q))
        for g, q in _GROUP_QUERIES.items()
        if q is not None
    }


def _classify_hop(mcs_frac: float, murcko_changed: bool) -> str:
    if mcs_frac < HOP_MCS_HOP_MAX or murcko_changed:
        return "scaffold_hop"
    if mcs_frac >= HOP_MCS_DECORATION_MIN:
        return "single_region"
    return "scaffold_decoration"


def _magnitude_class(task: str, delta: float) -> str:
    for thresh, label in MAGNITUDE_BINS[task]:
        if delta < thresh:
            return label
    return "large"


def _pharmacophores(m: Chem.Mol) -> tuple[str, ...]:
    return tuple(
        name
        for name, q in _PHARM_QUERIES.items()
        if q is not None and m.HasSubstructMatch(q)
    )


def _pharmacophore_status(src_ph: tuple, tgt_ph: tuple) -> str:
    s, t = set(src_ph), set(tgt_ph)
    if s & t:
        return "retained"
    if t and not s:
        return "formed"
    if s and not t:
        return "lost"
    return "none"


def _qed_components(mi: Chem.Mol, mo: Chem.Mol) -> dict:
    ps, pt = QED.properties(mi), QED.properties(mo)
    params = QED.adsParameters
    out = {}
    for c in QED_COMPONENTS:
        vs, vt = float(getattr(ps, c)), float(getattr(pt, c))
        ds, dt = float(QED.ads(vs, params[c])), float(QED.ads(vt, params[c]))
        out[c] = {
            "source": round(vs, 3),
            "target": round(vt, 3),
            "delta": round(vt - vs, 3),
            "d_source": round(ds, 3),
            "d_target": round(dt, 3),
            "d_improved": dt > ds + 1e-6,
        }
    return out


_STRONG_BASE = {"aliphatic_amine", "amidine"}


def _basicity(mi: Chem.Mol) -> tuple[str | None, bool | None]:
    classes: list[str] = []
    for a in mi.GetAtoms():
        if a.GetFormalCharge() <= 0:
            continue
        if a.GetSymbol() != "N":
            classes.append("other")
            continue
        nbrs = list(a.GetNeighbors())
        if a.GetIsAromatic():
            classes.append("pyridinium")
        elif any(
            nb.GetSymbol() == "C"
            and any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(nb).GetSymbol() == "N"
                for b in nb.GetBonds()
            )
            for nb in nbrs
        ):
            classes.append("amidine")
        elif any(nb.GetIsAromatic() for nb in nbrs):
            classes.append("anilinium")
        elif any(
            nb.GetSymbol() == "C"
            and any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(nb).GetSymbol() == "O"
                for b in nb.GetBonds()
            )
            for nb in nbrs
        ):
            classes.append("acylammonium")
        else:
            classes.append("aliphatic_amine")
    if not classes:
        return None, None
    uniq = set(classes)
    cls = next(iter(uniq)) if len(uniq) == 1 else "mixed"
    protonated = all(c in _STRONG_BASE for c in classes)
    return cls, protonated


_STRONG_ACID = {"carboxylate", "sulfonate"}


def _acidity(mi: Chem.Mol) -> tuple[str | None, bool | None]:
    classes: list[str] = []
    for a in mi.GetAtoms():
        if a.GetFormalCharge() >= 0:
            continue
        if a.GetSymbol() != "O":
            classes.append("other")
            continue
        nbrs = list(a.GetNeighbors())
        if any(
            nb.GetSymbol() == "C"
            and any(
                b.GetBondType() == Chem.BondType.DOUBLE
                and b.GetOtherAtom(nb).GetSymbol() == "O"
                for b in nb.GetBonds()
            )
            for nb in nbrs
        ):
            classes.append("carboxylate")
        elif any(nb.GetSymbol() == "S" for nb in nbrs):
            classes.append("sulfonate")
        elif any(nb.GetIsAromatic() for nb in nbrs):
            classes.append("phenolate")
        else:
            classes.append("other")
    if not classes:
        return None, None
    uniq = set(classes)
    cls = next(iter(uniq)) if len(uniq) == 1 else "mixed"
    deprotonated = all(c in _STRONG_ACID for c in classes)
    return cls, deprotonated


def _charge_change_mode(mi: Chem.Mol, mo: Chem.Mol, mcs) -> tuple[str, int, str | None]:
    fc_s, fc_t = _formal_charge(mi), _formal_charge(mo)
    if abs(fc_t) >= abs(fc_s) or fc_s == 0:
        return "none", 0, None
    charged_src = [a for a in mi.GetAtoms() if a.GetFormalCharge() != 0]
    if not charged_src:
        return "none", 0, None
    sign = "anionic" if fc_s < 0 else "cationic"
    core: set[int] = set()
    if mcs.numAtoms > 0 and mcs.smartsString:
        q = Chem.MolFromSmarts(mcs.smartsString)
        if q is not None:
            core = set(mi.GetSubstructMatch(q))
    removed = [a.GetIdx() for a in charged_src if a.GetIdx() not in core]
    if not removed:
        return "deprotonation", 0, sign
    if len(removed) == len(charged_src):
        return "removal", len(removed), sign
    return "mixed", len(removed), sign


def build_facts(
    task: str, source_smiles: str, target_smiles: str
) -> TdcPairFacts | None:
    mi = Chem.MolFromSmiles(source_smiles)
    mo = Chem.MolFromSmiles(target_smiles)
    if mi is None or mo is None:
        return None
    ci, co = Chem.MolToSmiles(mi), Chem.MolToSmiles(mo)

    mcs = rdFMCS.FindMCS(
        [mi, mo],
        timeout=10,
        completeRingsOnly=True,
        ringMatchesRingOnly=True,
    )
    ha_s, ha_t = mi.GetNumHeavyAtoms(), mo.GetNumHeavyAtoms()
    mcs_frac = mcs.numAtoms / max(ha_s, 1)
    ms, mt = _murcko(mi), _murcko(mo)
    murcko_changed = ms != mt

    gi, go = _count_groups(mi), _count_groups(mo)
    gd = {g: go[g] - gi[g] for g in gi if go[g] - gi[g] != 0}
    gained = {g: d for g, d in gd.items() if d > 0}
    lost = {g: -d for g, d in gd.items() if d < 0}

    fc_s, fc_t = _formal_charge(mi), _formal_charge(mo)
    val_s = oracle_value(task, ci)
    val_t = oracle_value(task, co)
    delta = val_t - val_s

    pharm = _pharmacophores(mo) if task == "drd2" else ()
    pharm_src = _pharmacophores(mi) if task == "drd2" else ()
    pharm_status = _pharmacophore_status(pharm_src, pharm) if task == "drd2" else None

    charge_mode, n_charged_removed, charge_sign = _charge_change_mode(mi, mo, mcs)
    basicity_class, protonated_phys = _basicity(mi)
    acidity_class, deprotonated_phys = _acidity(mi)

    qed_comp = _qed_components(mi, mo) if task == "qed" else None

    sim = DataStructs.TanimotoSimilarity(
        _MFP.GetFingerprint(mi), _MFP.GetFingerprint(mo)
    )

    return TdcPairFacts(
        task=task,
        source_canon=ci,
        target_canon=co,
        ha_source=ha_s,
        ha_target=ha_t,
        ha_delta=ha_t - ha_s,
        formal_charge_source=fc_s,
        formal_charge_target=fc_t,
        formal_charge_delta=fc_t - fc_s,
        mcs_num_atoms=mcs.numAtoms,
        mcs_frac_source=round(mcs_frac, 4),
        murcko_source=ms,
        murcko_target=mt,
        murcko_changed=murcko_changed,
        hop_class=_classify_hop(mcs_frac, murcko_changed),
        group_delta=gd,
        gained_groups=gained,
        lost_groups=lost,
        tanimoto_src_tgt=round(float(sim), 4),
        charge_change_mode=charge_mode,
        charged_atoms_removed=n_charged_removed,
        charge_basicity_class=basicity_class,
        protonated_at_phys_pH=protonated_phys,
        charge_change_sign=charge_sign,
        charge_acidity_class=acidity_class,
        deprotonated_at_phys_pH=deprotonated_phys,
        oracle_name=ORACLE_NAME[task],
        oracle_version=oracle_version(task),
        prop_value_source=round(val_s, 4),
        prop_value_target=round(val_t, 4),
        signed_delta=round(delta, 4),
        magnitude_class=_magnitude_class(task, delta),
        pharmacophore_status=pharm_status,
        pharmacophore_names=pharm,
        pharmacophore_names_source=pharm_src,
        qed_components=qed_comp,
    )
