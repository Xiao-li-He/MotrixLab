# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module

from . import ball_balance, go1, humanoid, quadruped, wbt  # noqa: F401 register envs

# The task directory has a hyphen and cannot appear in an import statement.
import_module(".microduck-kick-ball", __name__)
