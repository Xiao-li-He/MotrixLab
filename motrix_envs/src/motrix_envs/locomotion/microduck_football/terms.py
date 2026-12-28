# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observations, motion rewards and completion terms shared by football tasks."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import (
    ManagerContext,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ObservationTermCfg,
    ObsTerm,
    RewardTerm,
    RewardTermCfg,
    TerminationTerm,
    TerminationTermCfg,
)
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.mdp.observations import (
    ActionsObsCfg,
    BodyAngularVelocityObsCfg,
    BodyJointPosRelObsCfg,
    BodyJointVelObsCfg,
    BodyLinearVelocityObsCfg,
    BodyProjectedGravityObsCfg,
    CommandObsCfg,
)
from motrix_env_core.mdp.rewards import ActionRateRewardCfg
from motrix_envs.locomotion.ball_balance.mdp.observations import BallRelativePositionObsCfg, BallRelativeVelocityObsCfg
from motrix_envs.locomotion.ball_balance.mdp.rewards import UprightRewardCfg


def in_shooting_zone(ball: torch.Tensor) -> torch.Tensor:
    return (ball[:, 0].abs() <= 0.5) & (ball[:, 1].abs() <= 0.1)


def target_obs(ctx: ManagerContext, target: torch.Tensor) -> torch.Tensor:
    offset = target - ctx.sim["robot_base_pos"]
    return rotate_inverse(ctx.sim["robot_base_quat"], offset)


@configclass(kw_only=True)
class TargetObsCfg(ObservationTermCfg):
    target: tuple[float, float, float]

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(target_obs, torch.tensor(self.target))


@configclass
class FootballPolicyCfg(ManagerObservationGroupCfg):
    projected_gravity: BodyProjectedGravityObsCfg = BodyProjectedGravityObsCfg()
    base_lin_vel: BodyLinearVelocityObsCfg = BodyLinearVelocityObsCfg()
    base_ang_vel: BodyAngularVelocityObsCfg = BodyAngularVelocityObsCfg()
    ball_pos_b: BallRelativePositionObsCfg = BallRelativePositionObsCfg()
    ball_vel_b: BallRelativeVelocityObsCfg = BallRelativeVelocityObsCfg()
    dof_pos: BodyJointPosRelObsCfg = BodyJointPosRelObsCfg()
    dof_vel: BodyJointVelObsCfg = BodyJointVelObsCfg()
    actions: ActionsObsCfg = ActionsObsCfg()


@configclass
class ControlPolicyCfg(FootballPolicyCfg):
    target_b: TargetObsCfg = TargetObsCfg(target=(0.0, 0.0, 0.0))
    task_state: CommandObsCfg = CommandObsCfg(command_name="objective")


@configclass
class FootballObservationsCfg(ManagerObservationsCfg):
    policy: FootballPolicyCfg = FootballPolicyCfg()


def ball_offset(ctx: ManagerContext) -> torch.Tensor:
    return ctx.sim["ball_pos"][:, :2] - ctx.sim["robot_base_pos"][:, :2]


def upright_and_slow(ctx: ManagerContext) -> torch.Tensor:
    quat = ctx.sim["robot_base_quat"]
    up_z = 1.0 - 2.0 * quat[:, :2].square().sum(dim=1)
    linear_speed = torch.linalg.vector_norm(ctx.sim["robot_base_lin_vel"], dim=1)
    angular_speed = torch.linalg.vector_norm(ctx.sim["robot_base_ang_vel"], dim=1)
    return (up_z >= 0.9) & (linear_speed <= 0.12) & (angular_speed <= 0.75) & ~ctx.sim["trunk_on_floor"][:, 0].bool()


def approach_reward(ctx: ManagerContext) -> torch.Tensor:
    offset = ball_offset(ctx)
    distance = torch.linalg.vector_norm(offset, dim=1)
    speed = (offset * ctx.sim["robot_base_lin_vel"][:, :2]).sum(dim=1) / distance.clamp_min(1e-6)
    return speed * (distance > 0.18)


@configclass(kw_only=True)
class ApproachRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(approach_reward)


@configclass
class FootballRewardsCfg(ManagerRewardsCfg):
    approach: ApproachRewardCfg = ApproachRewardCfg(weight=2.0)
    upright: UprightRewardCfg = UprightRewardCfg(weight=0.25, sigma=0.2)
    action_rate: ActionRateRewardCfg = ActionRateRewardCfg(weight=-0.05)


def controlled_progress(ctx: ManagerContext, target: torch.Tensor) -> torch.Tensor:
    offset = target - ctx.sim["ball_pos"][:, :2]
    distance = torch.linalg.vector_norm(offset, dim=1)
    velocity = ctx.sim["ball_lin_vel"][:, :2]
    progress = (velocity * offset).sum(dim=1) / distance.clamp_min(1e-6)
    near = ball_offset(ctx).square().sum(dim=1) <= 0.30**2
    return progress * near


def objective_complete(ctx: ManagerContext) -> torch.Tensor:
    # The first objective observation is the completion flag for both control tasks.
    return ctx.commands["objective"].command[:, 0].bool()


def completion_reward(ctx: ManagerContext) -> torch.Tensor:
    return objective_complete(ctx).float()


@configclass(kw_only=True)
class CompletionCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(objective_complete)


@configclass(kw_only=True)
class CompletionRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(completion_reward)
