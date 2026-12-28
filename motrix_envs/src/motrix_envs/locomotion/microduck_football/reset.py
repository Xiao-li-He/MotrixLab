# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reset the robot and ball using a shared per-lane horizontal sample."""

from collections.abc import Mapping

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.sim import (
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    JointPositionWrite,
    JointVelocityWrite,
)


def reset_football(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    positions: torch.Tensor,
    robot_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    share_spawn_x: bool,
) -> None:
    x = 2.0 * ctx.rand.uniform((env_ids.numel(), 1), device=env_ids.device) - 1.0
    position = sim_writes["position"]
    position.copy_(positions)
    position[:, 1, 0] = x[:, 0]
    if share_spawn_x:
        position[:, 0, 0] = x[:, 0]
    sim_writes["rotation"].zero_()
    sim_writes["rotation"][:, 0] = robot_quat
    sim_writes["rotation"][:, 1, 3] = 1.0
    sim_writes["linear_velocity"].zero_()
    sim_writes["angular_velocity"].zero_()
    sim_writes["joint_position"].copy_(joint_pos)
    sim_writes["joint_velocity"].zero_()


@configclass(kw_only=True)
class FootballResetCfg(EventCfg):
    mode: str = "reset"
    ball_y: float
    ball_radius: float
    share_spawn_x: bool = False

    def __call__(self, ctx: BuildContext) -> EventTerm:
        robot = ctx.model.bodies["robot"]
        ball = ctx.model.bodies["ball"]
        bodies = (robot.base_link_name, ball.base_link_name)
        positions = torch.stack(
            (robot.init_base_position, robot.init_base_position.new_tensor((0.0, self.ball_y, self.ball_radius)))
        )
        return EventTerm(
            reset_football,
            positions,
            robot.init_base_quat,
            robot.init_joint_pos,
            self.share_spawn_x,
            mode=self.mode,
            sim_writes={
                "position": BodyPositionWrite(bodies),
                "rotation": BodyRotationWrite(bodies),
                "linear_velocity": BodyLinearVelocityWrite(bodies),
                "angular_velocity": BodyAngularVelocityWrite(bodies),
                "joint_position": JointPositionWrite(robot.joint_names),
                "joint_velocity": JointVelocityWrite(robot.joint_names),
            },
        )
