from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TDC_TASKS: tuple[str, ...] = ("drd2", "qed", "logp")

TASK_OBJECTIVE: dict[str, str] = {
    "drd2": "increase its DRD2 inhibitory activity",
    "qed": "increase its QED drug-likeness",
    "logp": "increase its penalized logP",
}

TASK_PROP_NAME: dict[str, str] = {
    "drd2": "DRD2 activity",
    "qed": "QED",
    "logp": "penalized logP",
}

ORACLE_NAME: dict[str, str] = {
    "drd2": "tdc.DRD2(drd2_current,ECFP-RF)",
    "qed": "rdkit.Chem.QED.qed",
    "logp": "tdc.chem_utils.penalized_logp",
}

ADDITIVE_PROP: dict[str, str] = {
    "logp": "additive",
    "qed": "component",
    "drd2": "oracle",
}

QED_COMPONENTS: tuple[str, ...] = ("MW", "ALOGP", "AROM", "ALERTS")

CONTRACT: str = "explicit_property_redesign"
TRACE_VARIANT: str = "tdc_redesign_v1"
SYSTEM_PRESET_KEY: str = "tdc_redesign_v1"

TRACE_VARIANT_SFTB: str = "tdc_sftb_aligned_v1"
SYSTEM_PRESET_KEY_SFTB: str = "tdc_sftb_aligned_v1"

TRACE_VARIANT_EXPLANATORY_V2: str = "tdc_explanatory_v2"
SYSTEM_PRESET_KEY_EXPLANATORY_V2: str = "tdc_explanatory_v2"

TRACE_VARIANT_DESIGN_CONTROL_V1: str = "tdc_design_control_v1"
SYSTEM_PRESET_KEY_DESIGN_CONTROL_V1: str = "tdc_design_control_v1"


DIFF_GROUPS: tuple[str, ...] = (
    "amide",
    "ester",
    "carboxyl",
    "ketone",
    "aldehyde",
    "hydroxyl",
    "amine",
    "nitro",
    "nitrile",
    "thiol",
    "sulfide",
    "sulfoxide",
    "sulfone",
    "F",
    "Cl",
    "Br",
    "I",
    "benzene_ring",
)

LOGP_GROUP_DIRECTION: dict[str, int] = {
    "hydroxyl": -1,
    "amide": -1,
    "carboxyl": -1,
    "amine": -1,
    "nitro": -1,
    "nitrile": -1,
    "ketone": -1,
    "aldehyde": -1,
    "sulfone": -1,
    "sulfoxide": -1,
    "thiol": -1,
    "F": +1,
    "Cl": +1,
    "Br": +1,
    "I": +1,
    "benzene_ring": +1,
    "sulfide": +1,
}

QED_GROUP_DIRECTION: dict[str, int] = {
    "Cl": -1,
    "Br": -1,
    "I": -1,
    "F": -1,
    "nitro": -1,
    "benzene_ring": -1,
    "sulfone": -1,
}

GROUP_DIRECTION_TABLE: dict[str, dict[str, int]] = {
    "logp": LOGP_GROUP_DIRECTION,
    "qed": QED_GROUP_DIRECTION,
}

DRD2_PHARMACOPHORE_SMARTS: dict[str, str] = {
    "aryl-piperazine": "[c]N1CCNCC1",
    "aryl-piperidine": "[c]C1CCNCC1",
}

HOP_MCS_DECORATION_MIN: float = 0.70
HOP_MCS_HOP_MAX: float = 0.50
HopClass = Literal["single_region", "scaffold_decoration", "scaffold_hop"]

MAGNITUDE_BINS: dict[str, tuple[tuple[float, str], ...]] = {
    "drd2": ((0.70, "small"), (0.90, "medium")),
    "qed": ((0.13, "small"), (0.19, "medium")),
    "logp": ((3.00, "small"), (5.00, "medium")),
}


@dataclass(frozen=True)
class TdcPairFacts:
    task: str
    source_canon: str
    target_canon: str
    ha_source: int
    ha_target: int
    ha_delta: int
    formal_charge_source: int
    formal_charge_target: int
    formal_charge_delta: int
    mcs_num_atoms: int
    mcs_frac_source: float
    murcko_source: str | None
    murcko_target: str | None
    murcko_changed: bool
    hop_class: str
    group_delta: dict[str, int]
    gained_groups: dict[str, int]
    lost_groups: dict[str, int]
    tanimoto_src_tgt: float
    charge_change_mode: str
    charged_atoms_removed: int
    charge_basicity_class: str | None
    protonated_at_phys_pH: bool | None
    charge_change_sign: str | None
    charge_acidity_class: str | None
    deprotonated_at_phys_pH: bool | None
    oracle_name: str
    oracle_version: str
    prop_value_source: float
    prop_value_target: float
    signed_delta: float
    magnitude_class: str
    pharmacophore_status: str | None
    pharmacophore_names: tuple[str, ...]
    pharmacophore_names_source: tuple[str, ...]
    qed_components: dict = None
    ecfp_sim_to_nearest_train_target: float | None = None


@dataclass(frozen=True)
class RowMeta:
    hop_class: str
    magnitude_class: str
    oracle_name: str
    oracle_version: str
    gained_groups: dict[str, int]
    lost_groups: dict[str, int]
    ha_delta: int
    formal_charge_delta: int
    charge_change_mode: str
    charge_basicity_class: str | None
    protonated_at_phys_pH: bool | None
    charge_change_sign: str | None
    charge_acidity_class: str | None
    deprotonated_at_phys_pH: bool | None
    murcko_changed: bool
    pharmacophore_status: str | None
    qed_desirability_improved: tuple
    ecfp_sim_to_nearest_train_target: float | None
    prop_value_source: float
    prop_value_target: float
    signed_delta: float
    target_smiles_canon: str
    property_evidence_mode: str


A5_BASE_HAZARDS: tuple[str, ...] = (
    "smiles_validity",
    "no_op_equals_input",
    "equals_train_target_memorization",
    "ecfp_sim_to_nearest_train_target",
)

A5_PER_TASK_HAZARDS: dict[str, tuple[str, ...]] = {
    "drd2": ("oracle_gaming_independent_classifier",),
    "qed": ("heavy_atom_floor", "tanimoto_to_input_floor"),
    "logp": ("penalized_logp_decomposition", "similarity_vs_gain_outlier"),
}

SEC_VERIFIER_STATUS: str = "deferred — sec_verifier_pending"


N_TRAIN_PER_TASK: int = 1500
N_TEST_PER_TASK: int = 500
STRATIFY_AXIS: str = "source_heavy_atoms"
N_STRATA: int = 5
SPLIT_SEED: int = 42

DATA_HOME: str = "data/tdc"
RAW_DIR: str = DATA_HOME + "/raw"
ORACLE_DIR: str = RAW_DIR + "/oracle"
TRAIN_DIR: str = DATA_HOME + "/train"
TEST_DIR: str = DATA_HOME + "/test"
TRACE_DIR: str = "data/train/tdc_explicit_redesign_trace"
AUDIT_DIR: str = "data/audits"

TRAIN_FILE_FMT: str = "sft_train_{task}.json"
TEST_FILE_FMT: str = "sft_test_{task}.json"
TRACE_FILE_FMT: str = "sft_{task}_redesign_v1.jsonl"
AUDIT_FILE_FMT: str = "tdc_redesign_audit_{task}.json"

TRACE_DIR_SFTB: str = "data/train/tdc_sftb_aligned_trace"
TRAIN_DIR_SFTB: str = DATA_HOME + "/TRAIN_pairmolgen_sftb"
TRACE_FILE_FMT_SFTB: str = "sft_{task}_sftb_aligned_v1.jsonl"
TRAIN_FILE_FMT_SFTB: str = "sft_train_{task}_sftb.json"
AUDIT_FILE_FMT_SFTB: str = "tdc_sftb_aligned_audit_{task}.json"

TRACE_DIR_EXPLANATORY_V2: str = "data/train/tdc_explanatory_v2_trace"
TRAIN_DIR_EXPLANATORY_V2: str = DATA_HOME + "/TRAIN_pairmolgen_explanatory_v2"
TRACE_FILE_FMT_EXPLANATORY_V2: str = "sft_{task}_explanatory_v2.jsonl"
TRAIN_FILE_FMT_EXPLANATORY_V2: str = "sft_train_{task}_explanatory_v2.json"
AUDIT_FILE_FMT_EXPLANATORY_V2: str = "tdc_explanatory_v2_audit_{task}.json"

TRACE_DIR_DESIGN_CONTROL_V1: str = "data/train/tdc_design_control_v1_trace"
TRAIN_DIR_DESIGN_CONTROL_V1: str = DATA_HOME + "/TRAIN_pairmolgen_design_control_v1"
TRACE_FILE_FMT_DESIGN_CONTROL_V1: str = "sft_{task}_design_control_v1.jsonl"
TRAIN_FILE_FMT_DESIGN_CONTROL_V1: str = "sft_train_{task}_design_control_v1.json"
AUDIT_FILE_FMT_DESIGN_CONTROL_V1: str = "tdc_design_control_v1_audit_{task}.json"


def row_id(task: str, split: str, idx: int) -> str:
    return f"tdc_{task}_{split}_{idx:04d}"
