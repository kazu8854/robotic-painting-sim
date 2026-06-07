"""Register the Paint Roller environments with Gymnasium."""

import gymnasium as gym

from .paint_roller_cfg import PaintRollerEnvCfg
from .paint_roller_env import PaintRollerEnv
from .paint_roller_simple_cfg import PaintRollerEnvCfg as PaintRollerSimpleCfg
from .paint_roller_simple_env import PaintRollerSimpleEnv

gym.register(
    id="Isaac-PaintRoller-Direct-v0",
    entry_point="tasks.paint_roller:PaintRollerEnv",
    kwargs={"cfg": PaintRollerEnvCfg()},
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PaintRoller-Simple-v0",
    entry_point="tasks.paint_roller:PaintRollerSimpleEnv",
    kwargs={"cfg": PaintRollerSimpleCfg()},
    disable_env_checker=True,
)
