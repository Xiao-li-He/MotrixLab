# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared scene assembly for the Microduck football tasks."""

from math import sqrt
from pathlib import Path

from motrix_robots.microduck import Microduck
from omegaconf import MISSING

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import BodyCfg, MjcfFileCfg, SystemCameraCfg
from motrix_env_core.manager import ManagerActionsCfg, ManagerBasedEnvCfg, ManagerTerminationsCfg, SimQueriesCfg
from motrix_env_core.manager.events import ManagerEventsCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.terminations import CollidingTerminationCfg
from motrix_env_core.sim import (
    ActuatorKpQuery,
    BodyJointPositionLimitsQuery,
    GeomPairCollidingQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
)
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg

from .reset import FootballResetCfg

BALL_RADIUS = 0.025
GOAL_Y = 0.5
GOAL_HALF_WIDTH = 0.5
GOAL_HEIGHT = 0.4
CONTROL_DT = 0.02
_ASSETS = Path(__file__).parent / "assets"
_BALL = "kick_ball"
_YAW_POS_Y = (0.0, 0.0, sqrt(0.5), sqrt(0.5))


@configclass
class FootballSceneObjsCfg(StandardSceneObjsCfg):
    ball: BodyCfg = MISSING


@configclass
class GoalSceneObjsCfg(FootballSceneObjsCfg):
    goal: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=_ASSETS / "goal.xml"),
        base_link_name="kick_goal",
        translation=(0.0, GOAL_Y, 0.0),
        rotation=_YAW_POS_Y,
    )


@configclass
class FootballActionsCfg(ManagerActionsCfg):
    joint_position: JointPositionActionCfg = JointPositionActionCfg(
        action_scale=0.5,
        action_scales_by_effort_limit_over_p_gain=False,
    )


@configclass
class FootballEventsCfg(ManagerEventsCfg):
    spawn: FootballResetCfg = MISSING


@configclass
class FootballTerminationsCfg(ManagerTerminationsCfg):
    fallen: CollidingTerminationCfg = CollidingTerminationCfg(
        termination_geoms=("trunk_collision",), ground_geom="floor"
    )


def football_cfg(
    *,
    robot_y: float,
    ball_y: float,
    share_spawn_x: bool = False,
    with_goal: bool = False,
    max_episode_seconds: float = 10.0,
) -> ManagerBasedEnvCfg:
    robot = Microduck(translation=(0.0, robot_y, 0.0), rotation=_YAW_POS_Y)
    ball = BodyCfg(model=MjcfFileCfg(file=_ASSETS / "ball.xml"), base_link_name=_BALL)
    objs = GoalSceneObjsCfg(robot=robot, ball=ball) if with_goal else FootballSceneObjsCfg(robot=robot, ball=ball)
    base = robot.resolved_base_link_name
    queries = SimQueriesCfg(
        data={
            "robot_base_pos": LinkPositionQuery(link=base),
            "robot_base_quat": LinkQuaternionQuery(link=base),
            "robot_base_lin_vel": LinkLinearVelocityQuery(link=base),
            "robot_base_ang_vel": LinkAngularVelocityQuery(link=base),
            "ball_pos": LinkPositionQuery(link=_BALL),
            "ball_lin_vel": LinkLinearVelocityQuery(link=_BALL),
            "trunk_on_floor": GeomPairCollidingQuery(pairs=(("trunk_collision", "floor"),)),
        },
        model={
            "actuator_kp": ActuatorKpQuery(),
            "robot_joint_position_limits": BodyJointPositionLimitsQuery(body=base),
        },
    )
    if with_goal:
        queries.data["foot_on_ball"] = GeomPairCollidingQuery(
            pairs=(("left_foot_collision", "kick_ball_geom"), ("right_foot_collision", "kick_ball_geom"))
        )
    return ManagerBasedEnvCfg(
        max_episode_seconds=max_episode_seconds,
        ctrl_dt=CONTROL_DT,
        sim=SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4),
        scene=StandardSceneCfg(
            system_camera=SystemCameraCfg(lookat=(0.0, -0.25, 0.1), distance=2.9, elevation=-40.0, azimuth=135.0),
            objs=objs,
        ),
        queries=queries,
        actions=FootballActionsCfg(),
        events=FootballEventsCfg(
            spawn=FootballResetCfg(ball_y=ball_y, ball_radius=BALL_RADIUS, share_spawn_x=share_spawn_x),
        ),
    )
