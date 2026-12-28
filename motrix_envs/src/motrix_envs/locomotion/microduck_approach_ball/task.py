# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Approach a randomly placed stationary ball."""

import torch

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerBasedEnvCfg, ManagerContext, ManagerEnv, TerminationTerm, TerminationTermCfg
from motrix_env_core.manager.context import BuildContext
from motrix_envs.locomotion.microduck_football.scene import FootballTerminationsCfg, football_cfg
from motrix_envs.locomotion.microduck_football.terms import (
    FootballObservationsCfg,
    FootballRewardsCfg,
    ball_offset,
)


def reach_ball(ctx: ManagerContext) -> torch.Tensor:
    distance = torch.linalg.vector_norm(ball_offset(ctx), dim=1)
    ctx.metrics["distance_to_ball"][:, 0] = distance
    quat = ctx.sim["robot_base_quat"]
    up_z = 1.0 - 2.0 * quat[:, :2].square().sum(dim=1)
    return (distance <= 0.18) & (up_z >= 0.9) & ~ctx.sim["trunk_on_floor"][:, 0].bool()


@configclass(kw_only=True)
class ReachBallCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(reach_ball, metric_names=("distance_to_ball",))


@configclass
class TerminationsCfg(FootballTerminationsCfg):
    success: ReachBallCfg = ReachBallCfg()


@registry.envcfg("microduck-approach-ball")
def make_approach_ball_cfg() -> ManagerBasedEnvCfg:
    """Walk to a stationary ball placed at a random horizontal offset.

    zh_CN: 让 Microduck 走近随机放置的静止球。
    """
    cfg = football_cfg(robot_y=-0.5, ball_y=0.0)
    cfg.observations = FootballObservationsCfg()
    cfg.rewards = FootballRewardsCfg()
    cfg.terminations = TerminationsCfg()
    return cfg


registry.env("microduck-approach-ball")(ManagerEnv)
