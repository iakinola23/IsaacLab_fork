# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward and termination functions for the Franka deformable lifting environment.

Reward terms target either a volumetric/surface :class:`~isaaclab.assets.DeformableObject`
(particle data lives on ``data.nodal_pos_w`` / ``data.root_pos_w``) or a cable that is an
:class:`~isaaclab.assets.Articulation` whose per-segment positions live on ``data.body_pos_w``.
Each reward picks the right access path via :func:`_points_w` / :func:`_com_w`; downstream
math is shared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, subtract_frame_transforms

from .coupling import VBD_ENTRY_NAME, active_solver, is_coupled, vbd_entry_solver, vbd_entry_view

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, DeformableObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import FrameTransformer


def _points_w(asset: DeformableObject | Articulation) -> torch.Tensor:
    """Return per-asset point cloud positions in world frame, shape ``[num_envs, K, 3]`` [m].

    For a deformable object, ``K`` is the number of FEM nodes. For a cable
    articulation, ``K`` is the number of segments.
    """
    if hasattr(asset.data, "nodal_pos_w"):
        return wp.to_torch(asset.data.nodal_pos_w)
    return asset.data.body_pos_w.torch


def _com_w(asset: DeformableObject | Articulation) -> torch.Tensor:
    """Return the asset's centre of mass in world frame, shape ``[num_envs, 3]`` [m].

    For a deformable object this is :attr:`DeformableObject.data.root_pos_w` (already
    the COM). For a cable articulation it is the mean of the per-segment positions.
    """
    if hasattr(asset.data, "nodal_pos_w"):
        return wp.to_torch(asset.data.root_pos_w)
    return asset.data.body_pos_w.torch.mean(dim=1)


def object_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward if the asset's COM is above a minimum height.

    Args:
        env: The environment instance.
        minimal_height: Minimum COM height [m].
        asset_cfg: The deformable or cable entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    com_z = _com_w(asset)[:, 2]
    return torch.where(com_z > minimal_height, 1.0, 0.0)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    asset_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward reaching the asset's nearest point with the end-effector.

    Args:
        env: The environment instance.
        std: The tanh kernel standard deviation [m].
        asset_cfg: The deformable or cable entity.
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    points_w = _points_w(asset)
    ee_w = wp.to_torch(ee_frame.data.target_pos_w)[..., 0, :]
    distance = torch.linalg.norm(points_w - ee_w.unsqueeze(1), dim=2).min(dim=1).values
    # A diverged solve can make the EE/asset pose non-finite; treat it as "not reaching" (0) so a
    # single blown-up step cannot poison the episodic reward log before the divergence guard resets.
    return torch.nan_to_num(1.0 - torch.tanh(distance / std), nan=0.0, posinf=0.0, neginf=0.0)


def _gripper_finger_force(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per-env ``[left, right]`` finger contact-force magnitudes [N], shape ``[num_envs, 2]``.

    The proxy gripper fingers and the plug are simulated by the coupled solver's destination
    (VBD) sub-solver, whose ``body_forces`` holds the net contact wrench per body [N] in world
    frame. The finger body indices are a per-env constant, so they are resolved once and cached.
    """
    cache = getattr(env, "_grasp_finger_force_cache", None)
    if cache is None:
        coupled = active_solver(env)
        if coupled is None or not is_coupled(coupled):
            raise RuntimeError(
                f"object_grasped requires a coupled solver with a {VBD_ENTRY_NAME!r} VBD entry"
                " exposing `body_forces`; configure the scene with a `CouplerProxyCfg`."
            )
        solver = vbd_entry_solver(coupled)
        labels = list(vbd_entry_view(coupled).body_label)
        left = [i for i, label in enumerate(labels) if label.endswith("leftfinger")]
        right = [i for i, label in enumerate(labels) if label.endswith("rightfinger")]
        idx = torch.tensor([left, right], dtype=torch.long, device=env.device).t().contiguous()
        cache = (solver, idx)
        env._grasp_finger_force_cache = cache
    solver, idx = cache
    return wp.to_torch(solver.body_forces)[idx].norm(dim=-1)


def _is_grasped(
    env: ManagerBasedRLEnv,
    force_threshold: float,
    reach_threshold: float,
    asset_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Boolean grasp mask, shape ``(num_envs,)``.

    A grasp requires that both fingers exert a contact force above ``force_threshold`` [N] (so the
    plug is pinched -- equal and opposite forces act on the plug and the gripper) and that the
    end-effector is within ``reach_threshold`` [m] of the plug's nearest point. The finger force is
    the net contact wrench and cannot tell the plug from other contacted bodies (e.g. the socket
    walls), so the proximity gate is what makes the grasp plug-specific: a held plug sits at the
    grasp point (~0 m), while pressing the walls leaves the plug outside ``reach_threshold``. Contact
    forces are read from the coupled solver via :func:`_gripper_finger_force`. A non-finite distance
    from a diverged solve fails the comparison (-> not grasped).
    """
    grasped = (_gripper_finger_force(env) > force_threshold).all(dim=1)

    asset = env.scene[asset_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    points_w = _points_w(asset)
    ee_w = wp.to_torch(ee_frame.data.target_pos_w)[..., 0, :]
    distance = torch.linalg.norm(points_w - ee_w.unsqueeze(1), dim=2).min(dim=1).values
    return grasped & (distance < reach_threshold)


def object_grasped(
    env: ManagerBasedRLEnv,
    force_threshold: float,
    reach_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Fixed reward when the gripper has grasped the plug (see :func:`_is_grasped`).

    Args:
        env: The environment instance.
        force_threshold: Minimum per-finger contact force for a grasp [N].
        reach_threshold: Maximum end-effector distance to the plug [m].
        asset_cfg: The plug entity.
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``; ``1`` when grasped, else ``0``.
    """
    return _is_grasped(env, force_threshold, reach_threshold, asset_cfg, ee_frame_cfg).float()


def object_com_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of the goal position by the asset's COM (tanh kernel).

    Only credits when the COM is above ``minimal_height`` (i.e. the object is lifted).
    The command is interpreted as ``[x, y, z, qw, qx, qy, qz]`` in the robot's root frame.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        wp.to_torch(robot.data.root_pos_w), wp.to_torch(robot.data.root_quat_w), des_pos_b
    )
    com_w = _com_w(asset)
    distance = torch.linalg.norm(des_pos_w - com_w, dim=1)
    return (com_w[:, 2] > minimal_height) * (1.0 - torch.tanh(distance / std))


def object_grasped_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    force_threshold: float,
    reach_threshold: float,
    asset_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Goal tracking (see :func:`object_com_goal_distance`) gated on grasping and aligning the plug.

    Extends :func:`object_com_goal_distance` with two multiplicative gates: the plug must be grasped
    (see :func:`_is_grasped`), and its long axis (body z) must point into the goal bore (the goal
    frame's +x axis). The latter is the signed cosine between the two world-frame axes clamped to
    ``[0, 1]``, so credit fades as the plug tilts away and vanishes once it points past 90 deg or
    backward. Rotation about the long axis is left free (the plug is rotationally symmetric).

    Args:
        env: The environment instance.
        std: Tanh kernel scale for the goal distance [m].
        minimal_height: Minimum plug COM height to credit tracking [m].
        command_name: Name of the goal-pose command term.
        force_threshold: Minimum per-finger contact force for a grasp [N].
        reach_threshold: Maximum end-effector distance to the plug [m].
        asset_cfg: The plug entity.
        robot_cfg: The robot entity providing the root frame for the command.
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``.
    """
    tracking = object_com_goal_distance(env, std, minimal_height, command_name, asset_cfg, robot_cfg)
    grasped = _is_grasped(env, force_threshold, reach_threshold, asset_cfg, ee_frame_cfg)

    # Long-axis alignment: plug body z should point along the goal bore axis (goal frame +x).
    robot: Articulation = env.scene[robot_cfg.name]
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    _, des_quat_w = combine_frame_transforms(
        wp.to_torch(robot.data.root_pos_w), wp.to_torch(robot.data.root_quat_w), command[:, :3], command[:, 3:7]
    )
    z_hat = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3)
    x_hat = torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, 3)
    align = (quat_apply(asset.data.root_quat_w.torch, z_hat) * quat_apply(des_quat_w, x_hat)).sum(dim=1).clamp(0.0, 1.0)
    align = torch.nan_to_num(align, nan=0.0, posinf=0.0, neginf=0.0)
    return tracking * grasped.float() * align


_SOCKET_CFGS = (
    SceneEntityCfg("target_hole_top"),
    SceneEntityCfg("target_hole_bottom"),
    SceneEntityCfg("target_hole_left"),
    SceneEntityCfg("target_hole_right"),
)


def _socket_frame_w(
    env: ManagerBasedRLEnv,
    socket_cfgs: tuple[SceneEntityCfg, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Socket bore frame in world: mean of the four wall positions [m] with their shared orientation."""
    walls = [env.scene[cfg.name] for cfg in socket_cfgs]
    socket_pos_w = torch.stack([w.data.root_pos_w.torch for w in walls], dim=0).mean(dim=0)
    socket_quat_w = walls[0].data.root_quat_w.torch
    return socket_pos_w, socket_quat_w


def _plug_in_socket(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    socket_cfgs: tuple[SceneEntityCfg, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plug pose relative to the socket bore, shape ``(num_envs,)`` each.

    The socket frame is the mean of the four wall positions with their shared orientation;
    its x axis is the bore (insertion) axis. The plug's long axis is its body z axis.

    Returns:
        ``(axial, lateral, axis_cos)``: signed depth along the bore axis [m], radial offset from
        the axis [m], and ``|cos|`` between the plug and bore axes (1 = coaxial).
    """
    asset = env.scene[asset_cfg.name]
    plug_pos_w = _com_w(asset)
    plug_quat_w = asset.data.root_quat_w.torch
    socket_pos_w, socket_quat_w = _socket_frame_w(env, socket_cfgs)

    plug_pos_s, _ = subtract_frame_transforms(socket_pos_w, socket_quat_w, plug_pos_w)
    axial = plug_pos_s[:, 0]
    lateral = torch.linalg.norm(plug_pos_s[:, 1:], dim=1)

    z_hat = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(plug_pos_w)
    x_hat = torch.tensor([1.0, 0.0, 0.0], device=env.device).expand_as(plug_pos_w)
    axis_cos = (quat_apply(plug_quat_w, z_hat) * quat_apply(socket_quat_w, x_hat)).sum(dim=1).abs()
    return axial, lateral, axis_cos


def plug_socket_insertion(
    env: ManagerBasedRLEnv,
    std: float,
    depth: float,
    radius: float,
    min_axis_cos: float,
    force_threshold: float = 0.1,
    reach_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    socket_cfgs: tuple[SceneEntityCfg, ...] = _SOCKET_CFGS,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Dense peg-in-hole shaping: center the plug on the bore, align it, then seat it.

    Sums lateral centering (tanh kernel, scale ``std`` [m]), coaxial alignment, and an axial
    depth term that only credits once the plug is within ``radius`` [m] of the axis and aligned
    above ``min_axis_cos``. Depth is normalized by the bore ``depth`` [m] (seated at the center).
    The whole term is gated on the plug being grasped (see :func:`_is_grasped`) so the policy
    cannot earn it by maneuvering or dropping an ungrasped plug near the socket.

    Args:
        env: The environment instance.
        std: Lateral centering tanh kernel scale [m].
        depth: Bore depth used to normalize the axial seated term [m].
        radius: Max radial offset for the seated gate [m].
        min_axis_cos: Min ``|cos|`` between plug and bore axes for the seated gate.
        force_threshold: Minimum per-finger contact force for a grasp [N].
        reach_threshold: Maximum end-effector distance to the plug [m].
        asset_cfg: The plug entity.
        socket_cfgs: The four socket wall entities.
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``.
    """
    axial, lateral, axis_cos = _plug_in_socket(env, asset_cfg, socket_cfgs)
    centering = 1.0 - torch.tanh(lateral / std)
    seated = (1.0 - axial.abs() / depth).clamp(0.0, 1.0)
    gate = (lateral < radius) & (axis_cos > min_axis_cos)
    grasped = _is_grasped(env, force_threshold, reach_threshold, asset_cfg, ee_frame_cfg).float()
    return grasped * (centering + axis_cos + gate.float() * seated)


def plug_inserted(
    env: ManagerBasedRLEnv,
    depth_tol: float,
    radius: float,
    force_threshold: float = 0.1,
    reach_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    socket_cfgs: tuple[SceneEntityCfg, ...] = _SOCKET_CFGS,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Sparse success: ``1`` when the plug is grasped and its center is inside the socket bore.

    Gated on the plug being grasped (see :func:`_is_grasped`) so the policy cannot earn it by
    maneuvering or dropping a free plug into the socket. Orientation is not checked: the plug center
    being within the bore (``|axial| < depth_tol`` along the bore axis and ``lateral < radius`` from
    it) while grasped is sufficient.

    Args:
        env: The environment instance.
        depth_tol: Max ``|axial|`` distance from the bore center, i.e. the bore half-depth [m].
        radius: Max radial offset from the bore axis, i.e. the bore radius [m].
        force_threshold: Minimum per-finger contact force for a grasp [N].
        reach_threshold: Maximum end-effector distance to the plug [m].
        asset_cfg: The plug entity.
        socket_cfgs: The four socket wall entities.
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Reward tensor with shape ``(num_envs,)``.
    """
    axial, lateral, _ = _plug_in_socket(env, asset_cfg, socket_cfgs)
    seated = (axial.abs() < depth_tol) & (lateral < radius)
    grasped = _is_grasped(env, force_threshold, reach_threshold, asset_cfg, ee_frame_cfg)
    return (seated & grasped).float()


def gripper_close_action(env: ManagerBasedRLEnv, action_name: str = "gripper_action") -> torch.Tensor:
    """Penalty signal for commanding the gripper to close.

    The binary gripper action uses negative float actions for close commands and
    non-negative actions for open commands.

    Args:
        env: The environment instance.
        action_name: Name of the gripper action term.

    Returns:
        Tensor with shape ``(num_envs,)`` containing ``1`` when the gripper is
        commanded closed and ``0`` otherwise.
    """
    gripper_action = env.action_manager.get_term(action_name).raw_actions
    return torch.any(gripper_action < 0.0, dim=1).float()


def gripper_close_amount(env: ManagerBasedRLEnv, action_name: str = "gripper_action") -> torch.Tensor:
    """Penalty for commanding the binary gripper to close.

    For a binary gripper action, a negative raw action closes the fingers. Returns 1.0 when the
    gripper is commanded closed and 0.0 when open.

    Args:
        env: The environment instance.
        action_name: Name of the gripper action term.

    Returns:
        Tensor with shape ``(num_envs,)``; 1.0 when a close is commanded, else 0.0.
    """
    gripper_action = env.action_manager.get_term(action_name).raw_actions
    return (gripper_action < 0.0).float().mean(dim=1)


def object_com_below_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Termination signal when the asset's COM falls below ``minimum_height`` [m]."""
    asset = env.scene[asset_cfg.name]
    com_z = _com_w(asset)[:, 2]
    return com_z < minimum_height


def object_outside_table_bounds(
    env: ManagerBasedRLEnv,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Terminate if any asset point leaves the table footprint.

    Args:
        env: The environment instance.
        x_bounds: Allowed x-position range in the environment frame [m].
        y_bounds: Allowed y-position range in the environment frame [m].
        z_bounds: Allowed z-position range in the environment frame [m].
        asset_cfg: The deformable or cable entity.

    Returns:
        Boolean tensor with shape ``(num_envs,)``.
    """
    asset = env.scene[asset_cfg.name]
    points = _points_w(asset) - env.scene.env_origins.unsqueeze(1)
    outside_x = (points[..., 0] < x_bounds[0]) | (points[..., 0] > x_bounds[1])
    outside_y = (points[..., 1] < y_bounds[0]) | (points[..., 1] > y_bounds[1])
    outside_z = (points[..., 2] < z_bounds[0]) | (points[..., 2] > z_bounds[1])
    return torch.any(outside_x | outside_y | outside_z, dim=1)


def ee_below_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Termination signal when the end-effector falls below ``minimum_height`` [m].

    Height is measured in the environment frame (``z`` of the EE position with the env
    origin subtracted), so the threshold is independent of the environment's xy offset.

    Args:
        env: The environment instance.
        minimum_height: Minimum allowed EE height in the environment frame [m].
        ee_frame_cfg: The end-effector frame entity.

    Returns:
        Boolean tensor with shape ``(num_envs,)``.
    """
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_z = wp.to_torch(ee_frame.data.target_pos_w)[..., 0, 2] - env.scene.env_origins[:, 2]
    return ee_z < minimum_height


def _nonfinite(tensor: torch.Tensor) -> torch.Tensor:
    """Per-env mask, ``True`` where any element (over all but the first dim) is NaN or Inf."""
    return ~torch.isfinite(tensor).reshape(tensor.shape[0], -1).all(dim=1)


def assembly_velocity_out_of_bounds(
    env: ManagerBasedRLEnv,
    max_joint_vel: float,
    max_body_vel: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    asset_cfgs: tuple[SceneEntityCfg, ...] = (SceneEntityCfg("object"), SceneEntityCfg("cable")),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Termination signal when the arm or the manipulated assembly diverges.

    A divergence guard for RL: a blown-up coupled solve sends joint and body velocities far
    past normal manipulation speeds, and can jump straight to NaN/Inf. The magnitude check
    alone cannot catch the latter (``NaN > x`` is ``False``), so every quantity the rewards
    and observations read is also tested for finiteness: the arm joints, root, and body poses,
    the end-effector frame (read by the reaching reward), and the assembly bodies. Resetting
    the offending env stops a single unstable env from spreading NaNs through the shared solver
    state and poisoning the batch.

    Args:
        env: The environment instance.
        max_joint_vel: Maximum allowed arm joint speed [rad/s].
        max_body_vel: Maximum allowed assembly body speed [m/s].
        robot_cfg: The arm articulation.
        asset_cfgs: Assembly assets (e.g. plug, cable) whose body speeds are bounded.
        ee_frame_cfg: The end-effector frame transformer read by the reaching reward.

    Returns:
        Boolean tensor with shape ``(num_envs,)``.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    diverged = robot.data.joint_vel.torch.abs().amax(dim=-1) > max_joint_vel
    # NaN/Inf escape the magnitude tests, so flag the arm state explicitly. Body poses are
    # included because they feed the EE frame even when joints/root stay finite.
    for arm_state in (
        robot.data.joint_pos,
        robot.data.joint_vel,
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        robot.data.body_pos_w,
        robot.data.body_quat_w,
    ):
        diverged = diverged | _nonfinite(arm_state.torch)
    diverged = diverged | _nonfinite(wp.to_torch(env.scene[ee_frame_cfg.name].data.target_pos_w))
    for cfg in asset_cfgs:
        data = env.scene[cfg.name].data
        body_vel = data.body_lin_vel_w.torch.reshape(env.num_envs, -1, 3)
        diverged = diverged | (torch.linalg.norm(body_vel, dim=-1).amax(dim=-1) > max_body_vel)
        diverged = diverged | _nonfinite(body_vel) | _nonfinite(data.body_pos_w.torch)
    return diverged
