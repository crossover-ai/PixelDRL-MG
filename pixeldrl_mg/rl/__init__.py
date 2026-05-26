"""RL components: environment, rewards, and PA3C loss."""
from .environment import SegmentationEnv, StepRecord, bootstrap_value_for
from .loss import PA3CLossOutputs, compute_pa3c_loss
from .rewards import (
    BoundaryAwareReward,
    CompositeReward,
    DiceImprovementReward,
    FocalImprovementReward,
    REWARD_REGISTRY,
    SquaredErrorImprovementReward,
    build_reward,
)

__all__ = [
    "BoundaryAwareReward",
    "CompositeReward",
    "DiceImprovementReward",
    "FocalImprovementReward",
    "PA3CLossOutputs",
    "REWARD_REGISTRY",
    "SegmentationEnv",
    "SquaredErrorImprovementReward",
    "StepRecord",
    "bootstrap_value_for",
    "build_reward",
    "compute_pa3c_loss",
]
