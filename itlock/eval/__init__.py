"""Evaluation runner and paired statistical estimators."""

from itlock.eval.runner import (
    DeterministicMockBackend,
    GenerationBackend,
    TrialRecord,
    run_stage1_for_model,
    summarize_stage1_records,
)
from itlock.eval.stats import (
    BootstrapCI,
    ModelStage1Summary,
    Stage1GateVerdict,
    evaluate_stage1_gate,
    paired_bootstrap_ci,
)

__all__ = [
    "BootstrapCI",
    "DeterministicMockBackend",
    "GenerationBackend",
    "ModelStage1Summary",
    "Stage1GateVerdict",
    "TrialRecord",
    "evaluate_stage1_gate",
    "paired_bootstrap_ci",
    "run_stage1_for_model",
    "summarize_stage1_records",
]
