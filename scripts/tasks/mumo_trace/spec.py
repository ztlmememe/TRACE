from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from rdkit import Chem
    from scripts.tasks.site_motif_trace.analyzer import MoleculeDiff


MumoTask = Literal[
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
]

ShortTask = Literal["bdp", "bdq", "bpq"]

SHORT_TASK: dict[str, str] = {
    "bbbp+drd2+plogp": "bdp",
    "bbbp+drd2+qed": "bdq",
    "bbbp+plogp+qed": "bpq",
}

MUMO_TASKS: tuple[str, ...] = (
    "bbbp+drd2+plogp",
    "bbbp+drd2+qed",
    "bbbp+plogp+qed",
)


TRAIN_EVAL_AUDIT_PROPS: tuple[str, ...] = ("bbbp", "drd2", "plogp", "qed", "hia")

EVALUATOR_RULE_EXCLUDED_PROPS: tuple[str, ...] = ("mutagenicity",)
MONITORED_ONLY_PROPS: tuple[str, ...] = EVALUATOR_RULE_EXCLUDED_PROPS

ALL_TRACKED_PROPS: tuple[str, ...] = TRAIN_EVAL_AUDIT_PROPS + MONITORED_ONLY_PROPS

TASK_TO_REQUESTED: dict[str, tuple[str, ...]] = {
    "bbbp+drd2+plogp": ("bbbp", "drd2", "plogp"),
    "bbbp+drd2+qed": ("bbbp", "drd2", "qed"),
    "bbbp+plogp+qed": ("bbbp", "plogp", "qed"),
}

EVALUATOR_PRESENT_PROPS_TEST_BY_TASK: dict[str, tuple[str, ...]] = TASK_TO_REQUESTED


PROPERTY_LONGNAME_MAP: dict[str, str] = {
    "BBB permeability": "bbbp",
    "DRD2 inhibition": "drd2",
    "Penalized octanol-water partition coefficient (penalized logP)": "plogp",
    "QED": "qed",
}

Direction = Literal["increase", "decrease"]


@dataclass(frozen=True)
class ParsedDirective:
    task: str
    requested_props: tuple[str, ...]
    directions: tuple[str, ...]


def parse_mumo_instruction(text: str, expected_task: str) -> ParsedDirective: ...


StructuralMode = Literal["single_region", "composite"]
PropertyMode = Literal["synergy", "balanced_tradeoff", "regressive_tradeoff"]


DISJOINT_COMPONENT_THRESHOLD: int = 1


def count_disjoint_changed_components(
    in_mol: "Chem.Mol",
    tgt_mol: "Chem.Mol",
    in_changed_atoms: set[int],
    tgt_changed_atoms: set[int],
) -> int: ...


def classify_structural_mode(disjoint_components: int) -> str: ...


def classify_property_mode(
    requested_props: tuple[str, ...],
    side_scored_props: tuple[str, ...],
    metadata_changes: dict[str, float],
    dominant_motif: str | None,
    structural_mode: str,
    proxy_supports_all: bool,
) -> str: ...


@dataclass(frozen=True)
class PropertyBuckets:
    requested_props: tuple[str, ...]
    train_audit_props: tuple[str, ...]
    monitored_only_props: tuple[str, ...]
    train_audit_side_props: tuple[str, ...]
    target_verified_props: tuple[str, ...]
    eval_risk_props: tuple[str, ...]
    inference_hard_check_props: tuple[str, ...]
    metadata_changes: dict[str, float]


def classify_properties(
    task: str, metadata_props: dict[str, dict]
) -> PropertyBuckets: ...


TRACE_POLICY: Literal["all_honest_per_prop"] = "all_honest_per_prop"

RAW_INPUT_SHA256_PREFIXES: dict[str, str] = {
    "bbbp+drd2+plogp": "4f2a7a276c9552f8",
    "bbbp+drd2+qed": "0939eacca6333576",
    "bbbp+plogp+qed": "e31aab5ea6586e9d",
}

RAW_INPUT_VERSION_TAG: str = "4f2a7a276c9552f8-0939eacca6333576-e31aab5ea6586e9d"

EXPECTED_TRAIN_VS_EVAL_AUDIT: dict[str, dict[str, int]] = {
    "bbbp+drd2+plogp": {"total": 1500, "req3_pass": 1500, "train_audit_5_pass": 609},
    "bbbp+drd2+qed": {"total": 1500, "req3_pass": 1500, "train_audit_5_pass": 369},
    "bbbp+plogp+qed": {"total": 1500, "req3_pass": 1500, "train_audit_5_pass": 323},
}


def audit_raw_inputs(data_root: str) -> dict[str, dict]: ...


def proxy_supports_requested_directions(
    dominant_motif: str | None,
    requested_props: tuple[str, ...],
    deltas: dict[str, float],
) -> bool: ...


@dataclass
class MumoMoleculeDiff:
    base: "MoleculeDiff"
    task: str
    short_task: str
    parsed_directive: ParsedDirective
    property_buckets: PropertyBuckets
    disjoint_components: int
    structural_mode: str
    property_mode: str
    proxy_supports_all: bool
    sar_per_requested: dict[str, str] = field(default_factory=dict)
    delta_lines: dict[str, str] = field(default_factory=dict)


DATA_HOME: str = "data/mumo/raw"
TRAIN_DIR_NAME: str = "TRAIN_multi_prop"
TRAIN_FILE_FMT: str = "IND_sft_train_data_{task}.json"

OUT_A_DIR: str = "train/mumo_explanatory_trace"
OUT_B_DIR: str = "train/mumo_site_motif_trace"
OUT_A_FMT: str = "sft_{task}_explanatory_v2.jsonl"
OUT_B_FMT: str = "sft_{task}_site_motif_v1.jsonl"

TRACE_VARIANT_A: str = "mumo_explanatory_v2"
TRACE_VARIANT_B: str = "mumo_site_motif_v1"


def row_id(short_task: str, idx: int) -> str: ...
