# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Track one brief foot contact followed by a free shot."""

from dataclasses import dataclass

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext


@dataclass(frozen=True, slots=True)
class ShotState(CommandTerm):
    touch_count: torch.Tensor
    contact_steps: torch.Tensor
    touching: torch.Tensor
    invalid: torch.Tensor
    reached_ball: torch.Tensor
    just_reached_ball: torch.Tensor

    def update(self, ctx: ManagerContext) -> None:
        contacts = ctx.sim["ball_contacts"].bool()
        touching = contacts[:, :2].any(dim=1)
        count = self.touch_count + (touching & ~self.touching)
        steps = (self.contact_steps + 1) * touching
        self.command[:, 0] = count
        self.command[:, 1] = touching
        # Five 20 ms control samples allow a brief kick without sustained pushing.
        self.invalid.copy_((count > 1) | (steps > 5) | contacts[:, 2])
        offset = ctx.sim["ball_pos"][:, :2] - ctx.sim["robot_base_pos"][:, :2]
        nearby = offset.square().sum(dim=1) <= 0.18**2
        self.just_reached_ball.copy_(nearby & ~self.reached_ball)

    def advance(self, ctx: ManagerContext) -> None:
        self.touch_count.copy_(self.command[:, 0])
        self.touching.copy_(self.command[:, 1])
        self.contact_steps.add_(1).mul_(self.touching)
        self.reached_ball.logical_or_(self.just_reached_ball)

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.touch_count[env_ids] = 0
        self.contact_steps[env_ids] = 0
        self.touching[env_ids] = False
        self.invalid[env_ids] = False
        self.reached_ball[env_ids] = False
        self.just_reached_ball[env_ids] = False
        self.command[env_ids] = 0.0


@configclass(kw_only=True)
class ShotStateCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> ShotState:
        return ShotState(
            command=torch.zeros(ctx.num_envs, 2),
            touch_count=torch.zeros(ctx.num_envs, dtype=torch.int32),
            contact_steps=torch.zeros(ctx.num_envs, dtype=torch.int32),
            touching=torch.zeros(ctx.num_envs, dtype=torch.bool),
            invalid=torch.zeros(ctx.num_envs, dtype=torch.bool),
            reached_ball=torch.zeros(ctx.num_envs, dtype=torch.bool),
            just_reached_ball=torch.zeros(ctx.num_envs, dtype=torch.bool),
        )
