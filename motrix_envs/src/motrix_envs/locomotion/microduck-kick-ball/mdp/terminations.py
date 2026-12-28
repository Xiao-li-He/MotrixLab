# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Detect a ball beyond the goal line within the goal opening."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerContext, RewardTerm, RewardTermCfg, TerminationTerm, TerminationTermCfg
from motrix_env_core.manager.context import BuildContext

from .command import ShotState


def invalid_shot(ctx: ManagerContext) -> torch.Tensor:
    shot: ShotState = ctx.commands["shot"]
    return shot.invalid


@configclass(kw_only=True)
class InvalidShotCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(invalid_shot)


def kick_success(
    ctx: ManagerContext,
    spawn_xy: torch.Tensor,
    min_forward_distance: float,
    max_lateral_distance: float,
    max_ball_height: float,
) -> torch.Tensor:
    displacement = ctx.sim["ball_pos"][:, :2] - spawn_xy
    forward = displacement[:, 1]
    lateral = displacement[:, 0].abs()
    ctx.metrics["ball_forward_distance"][:, 0] = forward
    ctx.metrics["ball_lateral_distance"][:, 0] = lateral
    return goal_reached(ctx, forward, lateral, min_forward_distance, max_lateral_distance, max_ball_height)


def goal_reached(
    ctx: ManagerContext,
    forward: torch.Tensor,
    lateral: torch.Tensor,
    min_forward_distance: float,
    max_lateral_distance: float,
    max_ball_height: float,
) -> torch.Tensor:
    shot: ShotState = ctx.commands["shot"]
    return (
        (forward >= min_forward_distance)
        & (lateral <= max_lateral_distance)
        & (ctx.sim["ball_pos"][:, 2] <= max_ball_height)
        & (shot.command[:, 0] == 1)
        & (shot.command[:, 1] == 0)
        & ~shot.invalid
    )


def goal_reward(
    ctx: ManagerContext, spawn_xy: torch.Tensor, min_forward_distance: float, max_lateral_distance: float,
    max_ball_height: float,
) -> torch.Tensor:
    displacement = ctx.sim["ball_pos"][:, :2] - spawn_xy
    return goal_reached(
        ctx, displacement[:, 1], displacement[:, 0].abs(),
        min_forward_distance, max_lateral_distance, max_ball_height,
    ).float()


@configclass(kw_only=True)
class GoalRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        success = ctx.cfg.terminations.success
        return RewardTerm(
            goal_reward, torch.tensor(success.spawn_xy), success.min_forward_distance,
            success.max_lateral_distance, success.max_ball_height,
        )


@configclass(kw_only=True)
class KickSuccessCfg(TerminationTermCfg):
    spawn_xy: tuple[float, float]
    min_forward_distance: float
    max_lateral_distance: float
    max_ball_height: float

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(
            kick_success,
            torch.tensor(self.spawn_xy),
            self.min_forward_distance,
            self.max_lateral_distance,
            self.max_ball_height,
            metric_names=("ball_forward_distance", "ball_lateral_distance"),
        )
