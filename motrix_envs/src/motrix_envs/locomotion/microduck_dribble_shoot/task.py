# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Bring the ball to the shooting zone, score, then regain balance."""

from dataclasses import dataclass

import torch

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager import (
    ManagerBasedEnvCfg,
    ManagerContext,
    ManagerEnv,
    ManagerRewardsCfg,
    RewardTerm,
    RewardTermCfg,
)
from motrix_env_core.manager.commands import CommandCfg, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.mdp.rewards import ActionRateRewardCfg
from motrix_envs.locomotion.ball_balance.mdp.rewards import UprightRewardCfg
from motrix_envs.locomotion.microduck_football.scene import (
    BALL_RADIUS,
    CONTROL_DT,
    GOAL_HALF_WIDTH,
    GOAL_HEIGHT,
    GOAL_Y,
    FootballTerminationsCfg,
    football_cfg,
)
from motrix_envs.locomotion.microduck_football.terms import (
    CompletionCfg,
    CompletionRewardCfg,
    ControlPolicyCfg,
    FootballObservationsCfg,
    approach_reward,
    controlled_progress,
    in_shooting_zone,
    upright_and_slow,
)
_STAND_STEPS = round(1.0 / CONTROL_DT)
_GOAL_CROSSING_Y = GOAL_Y + BALL_RADIUS


@dataclass(frozen=True, slots=True)
class ShootObjective(CommandTerm):
    previous_ball: torch.Tensor
    touching: torch.Tensor
    valid_shot: torch.Tensor
    scored: torch.Tensor
    stand_steps: torch.Tensor

    def update(self, ctx: ManagerContext) -> None:
        ball = ctx.sim["ball_pos"]
        touching = ctx.sim["foot_on_ball"].any(dim=1)
        new_touch = touching & ~self.touching
        # A shot starts with a new foot contact in the shooting zone. A
        # subsequent contact replaces that shot, so dribbling over the line
        # cannot carry forward a valid release.
        zone = in_shooting_zone(self.previous_ball) | in_shooting_zone(ball)
        valid_shot = torch.where(new_touch, zone, self.valid_shot)
        crossed = (self.previous_ball[:, 1] < _GOAL_CROSSING_Y) & (ball[:, 1] >= _GOAL_CROSSING_Y)
        dy = ball[:, 1] - self.previous_ball[:, 1]
        fraction = ((_GOAL_CROSSING_Y - self.previous_ball[:, 1]) / dy.clamp_min(1e-6)).clamp(0.0, 1.0)
        at_line = torch.lerp(self.previous_ball, ball, fraction[:, None])
        inside_goal = (at_line[:, 0].abs() <= GOAL_HALF_WIDTH - BALL_RADIUS) & (
            at_line[:, 2] <= GOAL_HEIGHT - BALL_RADIUS
        )
        goal = crossed & inside_goal & valid_shot & ~touching
        scored = self.scored | goal
        next_steps = (self.stand_steps + 1) * (self.scored & upright_and_slow(ctx))
        self.command[:, 0] = next_steps >= _STAND_STEPS
        self.command[:, 1] = valid_shot
        self.command[:, 2] = scored
        self.command[:, 3] = next_steps / _STAND_STEPS

    def advance(self, ctx: ManagerContext) -> None:
        self.previous_ball.copy_(ctx.sim["ball_pos"])
        self.touching.copy_(ctx.sim["foot_on_ball"].any(dim=1))
        self.valid_shot.copy_(self.command[:, 1])
        self.scored.copy_(self.command[:, 2])
        self.stand_steps.copy_((self.command[:, 3] * _STAND_STEPS).round())

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.previous_ball[env_ids] = 0.0
        self.touching[env_ids] = False
        self.valid_shot[env_ids] = False
        self.scored[env_ids] = False
        self.stand_steps[env_ids] = 0
        self.command[env_ids] = 0.0


@configclass(kw_only=True)
class ShootObjectiveCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> ShootObjective:
        return ShootObjective(
            command=torch.zeros(ctx.num_envs, 4),
            previous_ball=torch.zeros(ctx.num_envs, 3),
            touching=torch.zeros(ctx.num_envs, dtype=torch.bool),
            valid_shot=torch.zeros(ctx.num_envs, dtype=torch.bool),
            scored=torch.zeros(ctx.num_envs, dtype=torch.bool),
            stand_steps=torch.zeros(ctx.num_envs, dtype=torch.int32),
        )


def shoot_progress(ctx: ManagerContext, zone_target: torch.Tensor) -> torch.Tensor:
    objective: ShootObjective = ctx.commands["objective"]
    valid_shot = objective.command[:, 1].bool()
    scored = objective.command[:, 2].bool()
    velocity = ctx.sim["ball_lin_vel"]
    directed_shot = velocity[:, 1] - velocity[:, 0].abs()
    dribble = 3.0 * controlled_progress(ctx, zone_target) + approach_reward(ctx)
    moving = torch.where(valid_shot, directed_shot, dribble)
    robot_speed = torch.linalg.vector_norm(ctx.sim["robot_base_lin_vel"], dim=1)
    return torch.where(scored, -robot_speed, moving)


@configclass(kw_only=True)
class ShootProgressCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(shoot_progress, torch.zeros(2))


@configclass
class CommandsCfg(ManagerCommandsCfg):
    objective: ShootObjectiveCfg = ShootObjectiveCfg()


@configclass
class RewardsCfg(ManagerRewardsCfg):
    progress: ShootProgressCfg = ShootProgressCfg(weight=5.0)
    upright: UprightRewardCfg = UprightRewardCfg(weight=0.25, sigma=0.2)
    action_rate: ActionRateRewardCfg = ActionRateRewardCfg(weight=-0.05)
    completion: CompletionRewardCfg = CompletionRewardCfg(weight=250.0)


@configclass
class TerminationsCfg(FootballTerminationsCfg):
    success: CompletionCfg = CompletionCfg()


@registry.envcfg("microduck-dribble-shoot")
def make_dribble_shoot_cfg() -> ManagerBasedEnvCfg:
    """Approach the ball, dribble to the shooting zone, score and stand.

    zh_CN: 让 Microduck 走近球、带球到射门区、进球并站稳。
    """
    cfg = football_cfg(robot_y=-1.0, ball_y=-0.5, with_goal=True, max_episode_seconds=15.0)
    cfg.commands = CommandsCfg()
    cfg.observations = FootballObservationsCfg(policy=ControlPolicyCfg())
    cfg.rewards = RewardsCfg()
    cfg.terminations = TerminationsCfg()
    return cfg


registry.env("microduck-dribble-shoot")(ManagerEnv)
