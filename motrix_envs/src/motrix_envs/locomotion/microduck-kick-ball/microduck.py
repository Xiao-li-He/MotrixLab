# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fixed-start directional ball kick for Microduck."""

from dataclasses import replace
from math import sqrt
from pathlib import Path

from motrix_robots.microduck import Microduck
from omegaconf import MISSING

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import BodyCfg, MjcfFileCfg, SystemCameraCfg
from motrix_env_core.manager import (
    ManagerActionsCfg,
    ManagerBasedEnvCfg,
    ManagerEnv,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ManagerTerminationsCfg,
    SimQueriesCfg,
)
from motrix_env_core.manager.events import ManagerEventsCfg
from motrix_env_core.manager.commands import ManagerCommandsCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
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
from motrix_env_core.mdp.terminations import CollidingTerminationCfg
from motrix_env_core.sim import (
    ActuatorKpQuery,
    BodyJointPositionLimitsQuery,
    GeomPairCollidingQuery,
    GeomSpecsQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
)
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.ball_balance.mdp.observations import BallRelativePositionObsCfg, BallRelativeVelocityObsCfg
from motrix_envs.locomotion.ball_balance.mdp.reset import BallResetCfg
from motrix_envs.locomotion.ball_balance.mdp.rewards import UprightRewardCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.reset import WalkStateResetCfg

from .mdp.command import ShotStateCfg
from .mdp.observations import TargetDirectionObsCfg
from .mdp.rewards import ApproachBallRewardCfg, DirectedBallVelocityRewardCfg, ReachBallRewardCfg
from .mdp.terminations import GoalRewardCfg, InvalidShotCfg, KickSuccessCfg

_BALL_NAME = "kick_ball"
_BALL_RADIUS = 0.025  # 5 cm diameter, matching ball.xml.
_BALL_SPAWN = (0.0, 0.0, _BALL_RADIUS)
_GOAL_DISTANCE = 0.5
_GOAL_WIDTH = 1.0
_GOAL_HEIGHT = 0.4


@configclass
class KickSceneObjsCfg(StandardSceneObjsCfg):
    ball: BodyCfg = MISSING
    goal: BodyCfg = MISSING


@configclass
class ActionsCfg(ManagerActionsCfg):
    joint_position: JointPositionActionCfg = JointPositionActionCfg(
        action_scale=0.5,
        action_scales_by_effort_limit_over_p_gain=False,
    )


@configclass
class CommandsCfg(ManagerCommandsCfg):
    shot: ShotStateCfg = ShotStateCfg()


@configclass
class PolicyObservationsCfg(ManagerObservationGroupCfg):
    projected_gravity: BodyProjectedGravityObsCfg = BodyProjectedGravityObsCfg()
    base_lin_vel: BodyLinearVelocityObsCfg = BodyLinearVelocityObsCfg()
    base_ang_vel: BodyAngularVelocityObsCfg = BodyAngularVelocityObsCfg()
    ball_pos_b: BallRelativePositionObsCfg = BallRelativePositionObsCfg()
    ball_vel_b: BallRelativeVelocityObsCfg = BallRelativeVelocityObsCfg()
    target_direction_b: TargetDirectionObsCfg = TargetDirectionObsCfg()
    dof_pos: BodyJointPosRelObsCfg = BodyJointPosRelObsCfg()
    dof_vel: BodyJointVelObsCfg = BodyJointVelObsCfg()
    actions: ActionsObsCfg = ActionsObsCfg()
    shot: CommandObsCfg = CommandObsCfg(command_name="shot")


@configclass
class ObservationsCfg(ManagerObservationsCfg):
    policy: PolicyObservationsCfg = PolicyObservationsCfg()


@configclass
class EventsCfg(ManagerEventsCfg):
    robot: WalkStateResetCfg = WalkStateResetCfg(ground_geom="floor")
    ball: BallResetCfg = BallResetCfg(ball_link_name=_BALL_NAME, spawn=_BALL_SPAWN, noise_scale=0.0)


@configclass
class RewardsCfg(ManagerRewardsCfg):
    approach_ball: ApproachBallRewardCfg = ApproachBallRewardCfg(weight=2.0)
    reach_ball: ReachBallRewardCfg = ReachBallRewardCfg(weight=25.0)
    goal: GoalRewardCfg = GoalRewardCfg(weight=250.0)
    directed_ball_velocity: DirectedBallVelocityRewardCfg = DirectedBallVelocityRewardCfg(weight=10.0)
    upright: UprightRewardCfg = UprightRewardCfg(weight=0.25, sigma=0.2)
    action_rate: ActionRateRewardCfg = ActionRateRewardCfg(weight=-0.05)


@configclass
class TerminationsCfg(ManagerTerminationsCfg):
    invalid_shot: InvalidShotCfg = InvalidShotCfg()
    success: KickSuccessCfg = KickSuccessCfg(
        spawn_xy=_BALL_SPAWN[:2],
        min_forward_distance=_GOAL_DISTANCE + _BALL_RADIUS,
        max_lateral_distance=_GOAL_WIDTH / 2 - _BALL_RADIUS,
        max_ball_height=_GOAL_HEIGHT - _BALL_RADIUS,
    )
    fallen: CollidingTerminationCfg = CollidingTerminationCfg(
        termination_geoms=("trunk_collision",), ground_geom="floor"
    )


@configclass
class MicroduckKickBallEnvCfg(ManagerBasedEnvCfg):
    max_episode_seconds: float = 10.0
    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4)
    ctrl_dt: float = 0.02
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def for_play(self) -> "MicroduckKickBallEnvCfg":
        return replace(self, play_success_hold_seconds=3.0)


@registry.envcfg("microduck-kick-ball")
def make_microduck_kick_ball_cfg() -> MicroduckKickBallEnvCfg:
    """Kick a stationary ball along a fixed direction with Microduck.

    zh_CN: 让 Microduck 将静止的球踢向固定方向。
    """
    quarter_turn = (0.0, 0.0, sqrt(0.5), sqrt(0.5))
    robot = Microduck(translation=(0.0, -1.0, 0.0), rotation=quarter_turn)
    base_link = robot.resolved_base_link_name
    terminations = TerminationsCfg()
    return MicroduckKickBallEnvCfg(
        terminations=terminations,
        scene=StandardSceneCfg(
            system_camera=SystemCameraCfg(lookat=(0.0, -0.22, 0.1), distance=2.3, elevation=-35.0, azimuth=135.0),
            objs=KickSceneObjsCfg(
                robot=robot,
                ball=BodyCfg(
                    model=MjcfFileCfg(file=Path(__file__).parent / "assets" / "ball.xml"),
                    base_link_name=_BALL_NAME,
                ),
                goal=BodyCfg(
                    model=MjcfFileCfg(file=Path(__file__).parent / "assets" / "goal.xml"),
                    base_link_name="kick_goal",
                    translation=(0.0, _GOAL_DISTANCE, 0.0),
                    rotation=quarter_turn,
                ),
            ),
        ),
        queries=SimQueriesCfg(
            data={
                "robot_base_pos": LinkPositionQuery(link=base_link),
                "robot_base_lin_vel": LinkLinearVelocityQuery(link=base_link),
                "robot_base_quat": LinkQuaternionQuery(link=base_link),
                "ball_pos": LinkPositionQuery(link=_BALL_NAME),
                "ball_lin_vel": LinkLinearVelocityQuery(link=_BALL_NAME),
                "ball_contacts": GeomPairCollidingQuery(
                    pairs=(
                        ("left_foot_collision", "kick_ball_geom"),
                        ("right_foot_collision", "kick_ball_geom"),
                        ("trunk_collision", "kick_ball_geom"),
                    ),
                ),
            },
            model={
                "actuator_kp": ActuatorKpQuery(),
                "geoms": GeomSpecsQuery(names=("floor",)),
                "robot_joint_position_limits": BodyJointPositionLimitsQuery(body=base_link),
            },
        ),
    )


registry.env("microduck-kick-ball")(ManagerEnv)
