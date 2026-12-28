# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Bring the ball to the target and settle both robot and ball."""

from dataclasses import dataclass

import torch

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerBasedEnvCfg, ManagerContext, ManagerEnv, RewardTerm, RewardTermCfg
from motrix_env_core.manager.commands import CommandCfg, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext
from motrix_envs.locomotion.microduck_football.scene import CONTROL_DT, FootballTerminationsCfg, football_cfg
from motrix_envs.locomotion.microduck_football.terms import (
    CompletionCfg,
    CompletionRewardCfg,
    ControlPolicyCfg,
    FootballObservationsCfg,
    FootballRewardsCfg,
    controlled_progress,
    in_shooting_zone,
    upright_and_slow,
)

_BALL_SPEED_LIMIT = 0.10
_HOLD_STEPS = round(0.5 / CONTROL_DT)


@dataclass(frozen=True, slots=True)
class StopObjective(CommandTerm):
    hold_steps: torch.Tensor

    def update(self, ctx: ManagerContext) -> None:
        ball_speed = torch.linalg.vector_norm(ctx.sim["ball_lin_vel"], dim=1)
        ready = in_shooting_zone(ctx.sim["ball_pos"]) & (ball_speed <= _BALL_SPEED_LIMIT) & upright_and_slow(ctx)
        next_steps = (self.hold_steps + 1) * ready
        self.command[:, 0] = next_steps >= _HOLD_STEPS
        self.command[:, 1] = next_steps / _HOLD_STEPS

    def advance(self, ctx: ManagerContext) -> None:
        self.hold_steps.copy_((self.command[:, 1] * _HOLD_STEPS).round())

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.hold_steps[env_ids] = 0
        self.command[env_ids] = 0.0


@configclass(kw_only=True)
class StopObjectiveCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> StopObjective:
        return StopObjective(
            command=torch.zeros(ctx.num_envs, 2),
            hold_steps=torch.zeros(ctx.num_envs, dtype=torch.int32),
        )


def dribble_reward(ctx: ManagerContext, target: torch.Tensor) -> torch.Tensor:
    inside = in_shooting_zone(ctx.sim["ball_pos"])
    ball_speed = torch.linalg.vector_norm(ctx.sim["ball_lin_vel"], dim=1)
    robot_speed = torch.linalg.vector_norm(ctx.sim["robot_base_lin_vel"], dim=1)
    return torch.where(inside, -(ball_speed + robot_speed), controlled_progress(ctx, target))


@configclass(kw_only=True)
class DribbleRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(dribble_reward, torch.zeros(2))


@configclass
class CommandsCfg(ManagerCommandsCfg):
    objective: StopObjectiveCfg = StopObjectiveCfg()


@configclass
class RewardsCfg(FootballRewardsCfg):
    dribble: DribbleRewardCfg = DribbleRewardCfg(weight=8.0)
    completion: CompletionRewardCfg = CompletionRewardCfg(weight=250.0)


@configclass
class TerminationsCfg(FootballTerminationsCfg):
    success: CompletionCfg = CompletionCfg()


@registry.envcfg("microduck-kick-ball")
def make_dribble_stop_cfg() -> ManagerBasedEnvCfg:
    """Dribble to the center and settle the ball and robot.

    zh_CN: 让 Microduck 带球到中心，并让机器人和球保持低速。
    """
    cfg = football_cfg(robot_y=-0.64, ball_y=-0.5, share_spawn_x=True)
    cfg.commands = CommandsCfg()
    cfg.observations = FootballObservationsCfg(policy=ControlPolicyCfg())
    cfg.rewards = RewardsCfg()
    cfg.terminations = TerminationsCfg()
    return cfg


registry.env("microduck-kick-ball")(ManagerEnv)
