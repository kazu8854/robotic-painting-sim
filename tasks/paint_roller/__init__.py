"""Paint Roller RL Task for Isaac Lab."""

from .paint_roller_cfg import PaintRollerEnvCfg
from .paint_roller_env import PaintRollerEnv
from .paint_roller_simple_cfg import PaintRollerEnvCfg as PaintRollerSimpleCfg
from .paint_roller_simple_env import PaintRollerSimpleEnv

__all__ = ["PaintRollerEnvCfg", "PaintRollerEnv", "PaintRollerSimpleCfg", "PaintRollerSimpleEnv"]
