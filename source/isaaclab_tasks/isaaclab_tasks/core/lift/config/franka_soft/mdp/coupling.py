# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared accessors for the proxy-coupled solver used by the cable / plug tasks.

The cable and plug environments run a :class:`~isaaclab_contrib.coupling.CouplerProxyCfg`
with two named entries: the arm in an MJWarp entry (:data:`RIGID_ENTRY_NAME`) and the
cable / plug / socket bodies in a VBD entry (:data:`VBD_ENTRY_NAME`). Reset events and
grasp rewards need the VBD sub-solver and its model view, so the name-based lookups live
here rather than being repeated (and hardcoded) at each call site.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from newton import ModelView
    from newton.solvers import SolverBase

    from isaaclab.envs import ManagerBasedEnv

RIGID_ENTRY_NAME = "rigid"
"""Name of the coupler entry holding the rigid arm (MJWarp)."""

VBD_ENTRY_NAME = "soft"
"""Name of the coupler entry holding the cable / plug / socket bodies (VBD)."""


def is_coupled(solver) -> bool:
    """Return whether ``solver`` is a Newton coupled solver exposing named entries."""
    return callable(getattr(solver, "solver", None)) and hasattr(solver, "_entries")


def vbd_entry_solver(solver, entry_name: str = VBD_ENTRY_NAME) -> SolverBase:
    """Return the sub-solver for ``entry_name``, or ``solver`` itself when not coupled.

    Args:
        solver: The active Newton solver (coupled or plain).
        entry_name: Name of the coupler entry holding the VBD bodies.

    Returns:
        The VBD sub-solver.

    Raises:
        RuntimeError: If ``solver`` is coupled but has no entry named ``entry_name``.
    """
    if not is_coupled(solver):
        return solver
    try:
        return solver.solver(entry_name)
    except KeyError:
        raise RuntimeError(
            f"The coupled solver has no entry named {entry_name!r}."
            f" Available entries: {sorted(solver._entries)}."
            " Name the VBD `CouplerEntryCfg` accordingly, or update"
            " `isaaclab_tasks.core.lift.config.franka_soft.mdp.coupling.VBD_ENTRY_NAME`."
        ) from None


def vbd_entry_view(solver, entry_name: str = VBD_ENTRY_NAME) -> ModelView:
    """Return the Newton ``ModelView`` for ``entry_name``.

    Args:
        solver: The active Newton coupled solver.
        entry_name: Name of the coupler entry holding the VBD bodies.

    Returns:
        The entry's model view, whose ``body_label`` gives per-entry body ordering.

    Raises:
        RuntimeError: If ``solver`` is not coupled or has no such entry.
    """
    if not is_coupled(solver):
        raise RuntimeError(
            "A coupled solver with named entries is required; configure the scene with a `CouplerProxyCfg`."
        )
    try:
        return solver.view(entry_name)
    except KeyError:
        raise RuntimeError(
            f"The coupled solver has no entry named {entry_name!r}. Available entries: {sorted(solver._entries)}."
        ) from None


def active_solver(env: ManagerBasedEnv):
    """Return the active Newton solver for ``env``."""
    return env.sim.physics_manager._solver
