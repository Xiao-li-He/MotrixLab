# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reward approaching the ball and shooting along world +Y."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerContext, RewardTerm, RewardTermCfg
from motrix_env_core.manager.context import BuildContext

from .command import ShotState


def reach_ball_reward(ctx: ManagerContext) -> torch.Tensor:
    shot: ShotState = ctx.commands["shot"]
    return shot.just_reached_ball.float()


@configclass(kw_only=True)
class ReachBallRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(reach_ball_reward)


def directed_ball_velocity_reward(ctx: ManagerContext) -> torch.Tensor:
    velocity = ctx.sim["ball_lin_vel"]
    shot = ctx.commands["shot"].command
    released = (shot[:, 0] == 1) & (shot[:, 1] == 0)
    return (velocity[:, 1] - velocity[:, 0].abs()) * released


def approach_ball_reward(ctx: ManagerContext) -> torch.Tensor:
    offset = ctx.sim["ball_pos"][:, :2] - ctx.sim["robot_base_pos"][:, :2]
    distance = torch.linalg.vector_norm(offset, dim=1)
    velocity = ctx.sim["robot_base_lin_vel"][:, :2]
    approach_speed = (offset * velocity).sum(dim=1) / distance.clamp_min(1e-6)
    return approach_speed * (ctx.commands["shot"].command[:, 0] == 0)


@configclass(kw_only=True)
class ApproachBallRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(approach_ball_reward)


@configclass(kw_only=True)
class DirectedBallVelocityRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(directed_ball_velocity_reward)
