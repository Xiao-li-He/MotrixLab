# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observations specific to the fixed world +Y target."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerContext, ObservationTermCfg, ObsTerm
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.math.quaternion import rotate_inverse


def target_direction_obs(ctx: ManagerContext, direction: torch.Tensor) -> torch.Tensor:
    base_quat = ctx.sim["robot_base_quat"]
    return rotate_inverse(base_quat, direction.expand(base_quat.shape[0], -1))


@configclass(kw_only=True)
class TargetDirectionObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(target_direction_obs, torch.tensor([0.0, 1.0, 0.0]))
