# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VBD Newton manager."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton import JointType, Model, ModelBuilder, eval_fk
from newton._src.usd.schemas import SchemaResolverNewton, SchemaResolverPhysx
from newton.solvers import SolverVBD

from isaaclab.physics import PhysicsManager
from isaaclab.sim.utils.stage import get_current_stage

from isaaclab_contrib.cable.cable_object import (
    add_registered_cables_to_builder,
    apply_cable_attachments_to_builder,
    clear_cable_builder_hooks,
    install_cable_builder_hooks,
)

from .deformable_object import (
    add_deformable_entry_to_builder,
    clear_deformable_builder_hooks,
    install_deformable_builder_hooks,
    setup_registered_deformable_fabric_sync,
)
from .newton_manager_cfg import NewtonModelSolverCfg, VBDSolverCfg

if TYPE_CHECKING:
    from isaaclab.sim.simulation_context import SimulationContext

logger = logging.getLogger(__name__)


@wp.kernel(enable_backward=False)
def _write_free_joint_q_from_body_q(
    free_joint_ids: wp.array(dtype=int),
    joint_q_start: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transformf),
    joint_q: wp.array(dtype=float),
):
    """Copy each FREE joint's child ``body_q`` transform into its ``joint_q`` slot.

    FREE joints store their pose as 7 floats matching the ``wp.transformf``
    layout, so this is a straight component copy.

    NOTE: Can be removed once VBD supports maximal coordinates with full state updates.
    """
    j = free_joint_ids[wp.tid()]
    child = joint_child[j]
    t = body_q[child]
    p = wp.transform_get_translation(t)
    r = wp.transform_get_rotation(t)
    q0 = joint_q_start[j]
    joint_q[q0 + 0] = p[0]
    joint_q[q0 + 1] = p[1]
    joint_q[q0 + 2] = p[2]
    joint_q[q0 + 3] = r[0]
    joint_q[q0 + 4] = r[1]
    joint_q[q0 + 5] = r[2]
    joint_q[q0 + 6] = r[3]


@wp.kernel(enable_backward=False)
def _and_bool_masks(
    requested: wp.array(dtype=wp.bool),
    allowed: wp.array(dtype=wp.bool),
    out: wp.array(dtype=wp.bool),
):
    """Elementwise ``out = requested and allowed`` over per-articulation FK masks."""
    i = wp.tid()
    out[i] = requested[i] and allowed[i]


@wp.kernel(enable_backward=False)
def _sync_cable_curve_points(
    fabric_points: wp.fabricarrayarray(dtype=wp.vec3f),
    fabric_world_matrices: wp.fabricarray(dtype=wp.mat44d),
    body_offsets: wp.fabricarray(dtype=wp.uint32),
    body_counts: wp.fabricarray(dtype=wp.uint32),
    last_edge_lengths: wp.fabricarray(dtype=wp.float32),
    body_q: wp.array(ndim=1, dtype=wp.transformf),
):
    """Reconstruct ``UsdGeomBasisCurves`` control points from cable body transforms."""
    i = wp.tid()
    offset = int(body_offsets[i])
    count = int(body_counts[i])
    inv_world = wp.inverse(wp.transpose(wp.mat44f(fabric_world_matrices[i])))

    for j in range(count):
        node_world = wp.transform_get_translation(body_q[offset + j])
        fabric_points[i][j] = wp.transform_point(inv_world, node_world)

    tail_world = wp.transform_point(body_q[offset + count - 1], wp.vec3(0.0, 0.0, float(last_edge_lengths[i])))
    fabric_points[i][count] = wp.transform_point(inv_world, tail_world)


def _apply_model_cfg(model: Model) -> None:
    """Apply the active solver cfg's :class:`NewtonModelCfg` to the finalized model.

    Sets the model-global ``soft_contact_ke/kd/mu``. Per-shape material defaults
    are applied earlier via ``builder.default_shape_cfg``, not here.
    """
    from isaaclab.physics import PhysicsManager

    solver_cfg = getattr(PhysicsManager._cfg, "solver_cfg", None)
    if not isinstance(solver_cfg, NewtonModelSolverCfg) or solver_cfg.model_cfg is None:
        return

    model_cfg = solver_cfg.model_cfg
    model.soft_contact_ke = float(model_cfg.soft_contact_ke)
    model.soft_contact_kd = float(model_cfg.soft_contact_kd)
    model.soft_contact_mu = float(model_cfg.soft_contact_mu)


class NewtonVBDManager(NewtonManager):
    """:class:`NewtonManager` specialization for the VBD solver.

    Always uses Newton's :class:`CollisionPipeline` for contact handling.
    """

    _newton_cable_body_offset_attr = "newton:cableBodyOffset"
    _newton_cable_body_count_attr = "newton:cableBodyCount"
    _newton_cable_last_edge_length_attr = "newton:cableLastEdgeLength"
    _curves_dirty: bool = False
    _cable_body_q_cpu = None
    _vbd_owned_art_mask: wp.array | None = None
    """``False`` for articulations VBD owns directly in ``body_q`` (CABLE or FREE joints), ``True`` elsewhere."""
    _fk_mask_scratch: wp.array | None = None
    """Scratch buffer holding ``requested and _vbd_owned_art_mask`` for a masked ``eval_fk``."""
    _free_joint_ids: wp.array | None = None
    """Indices of FREE joints whose ``body_q`` must be copied back to ``joint_q`` each step."""
    _fk_index_arrays_built: bool = False
    """Whether the lazy index arrays above have been built for the current model."""

    @classmethod
    def initialize(cls, sim_context: SimulationContext) -> None:
        """Initialize the manager with simulation context.

        Args:
            sim_context: Parent simulation context.

        TODO: Subclass should not override this method, once deformables
        supported on Newton import_usd, this can be unified with NewtonManager's
        implementation.
        """

        # Deformable body and cable registries plus extension hooks.
        # Experimental deformable/cable support registers callbacks here so the manager
        # and cloner can invoke them without hard-coding that logic.
        install_deformable_builder_hooks()
        install_cable_builder_hooks()

        super().initialize(sim_context)

    @classmethod
    def _solver_specific_clear(cls):
        """Clear VBD-specific state."""
        clear_deformable_builder_hooks()
        clear_cable_builder_hooks()
        cls._curves_dirty = False
        cls._cable_body_q_cpu = None
        cls._vbd_owned_art_mask = None
        cls._fk_mask_scratch = None
        cls._free_joint_ids = None
        cls._fk_index_arrays_built = False

    @classmethod
    def _mark_curves_dirty(cls) -> None:
        """Flag that cable curve points have changed and Fabric needs re-sync."""
        cls._curves_dirty = True

    @classmethod
    def _mark_state_dirty(cls) -> None:
        """Flag that all VBD state has changed and Fabric needs re-sync."""
        super()._mark_state_dirty()
        cls._mark_curves_dirty()

    @classmethod
    def _build_vbd_owned_art_mask(cls) -> None:
        """Build :attr:`_vbd_owned_art_mask`, excluding articulations with CABLE or FREE joints.

        Newton's ``eval_fk`` overwrites ``body_q`` for these joints, but VBD owns it directly.
        """
        model = cls._model
        if model is None or model.joint_type is None or model.joint_articulation is None:
            return
        if model.articulation_count == 0:
            return

        joint_type_np = model.joint_type.numpy()
        joint_articulation_np = model.joint_articulation.numpy()
        excluded_types = (int(JointType.CABLE), int(JointType.FREE))
        excluded_art_ids = {
            int(joint_articulation_np[j])
            for j in range(len(joint_type_np))
            if int(joint_type_np[j]) in excluded_types and int(joint_articulation_np[j]) >= 0
        }
        if not excluded_art_ids:
            return

        mask_np = np.ones(model.articulation_count, dtype=np.bool_)
        for art_id in excluded_art_ids:
            mask_np[art_id] = False
        cls._vbd_owned_art_mask = wp.array(mask_np, dtype=wp.bool, device=PhysicsManager._device)
        cls._fk_mask_scratch = wp.empty(model.articulation_count, dtype=wp.bool, device=PhysicsManager._device)

    @classmethod
    def _build_free_joint_ids(cls) -> None:
        """Cache FREE joint indices for the :func:`_write_free_joint_q_from_body_q` kernel.

        VBD integrates FREE-jointed rigids in ``body_q`` only, leaving the
        corresponding ``joint_q[0:7]`` slots stale. Newton's ``ArticulationView``
        reads root transforms from ``joint_q``, so without this writeback
        :attr:`RigidObjectData.body_com_pos_w` and friends never update.

        NOTE: Can be removed once VBD supports maximal coordinates with full state updates.
        """
        model = cls._model
        if model is None or model.joint_type is None or int(model.joint_count) == 0:
            return
        joint_type_np = model.joint_type.numpy()
        free_idx = np.where(joint_type_np == int(JointType.FREE))[0]
        if free_idx.size == 0:
            return
        cls._free_joint_ids = wp.array(free_idx.astype(np.int32), dtype=int, device=PhysicsManager._device)

    @classmethod
    def _ensure_fk_index_arrays(cls) -> None:
        """Build the lazy FK index arrays once per model.

        Built lazily (rather than at solver-build time) so the host-device transfers
        stay off the step path, where they would fail under CUDA graph capture.
        """
        if cls._fk_index_arrays_built:
            return
        cls._build_vbd_owned_art_mask()
        cls._build_free_joint_ids()
        cls._fk_index_arrays_built = True

    @classmethod
    def _eval_fk_impl(cls, world_reset_mask: wp.array | None, fk_mask: wp.array | None) -> None:
        """Run masked FK, skipping articulations VBD integrates directly in ``body_q``.

        Intersects the caller's per-articulation ``fk_mask`` with
        :attr:`_vbd_owned_art_mask` so cable and FREE-jointed articulations keep the pose
        the solver wrote, while every other articulation still gets Newton's ``eval_fk``.

        Args:
            world_reset_mask: Per-world mask of environments to reset (``None`` means all).
            fk_mask: Per-articulation mask of articulations to update (``None`` means all).
        """
        cls._ensure_fk_index_arrays()
        allowed = cls._vbd_owned_art_mask
        if allowed is None:
            super()._eval_fk_impl(world_reset_mask, fk_mask)
            return
        if fk_mask is None:
            effective = allowed
        else:
            effective = cls._fk_mask_scratch
            wp.launch(
                _and_bool_masks,
                dim=int(allowed.shape[0]),
                inputs=[fk_mask, allowed],
                outputs=[effective],
                device=PhysicsManager._device,
            )
        eval_fk(cls._model, cls._state_0.joint_q, cls._state_0.joint_qd, cls._state_0, effective)

    @classmethod
    def _run_solver_substeps(cls, contacts) -> None:
        """Run substeps, then sync FREE-joint ``joint_q`` from ``body_q``.

        See :meth:`_build_free_joint_ids` for why the writeback is required.

        Args:
            contacts: Contact set for this step, or ``None``.
        """
        super()._run_solver_substeps(contacts)
        if cls._free_joint_ids is None:
            return
        wp.launch(
            _write_free_joint_q_from_body_q,
            dim=int(cls._free_joint_ids.shape[0]),
            inputs=[
                cls._free_joint_ids,
                cls._model.joint_q_start,
                cls._model.joint_child,
                cls._state_0.body_q,
                cls._state_0.joint_q,
            ],
            device=PhysicsManager._device,
        )

    @classmethod
    def sync_curves_to_usd(cls) -> None:
        """Update cable ``UsdGeomBasisCurves.points`` from Newton ``body_q``.

        Runs on the CPU Fabric device because Kit/Hydra reads that bucket for
        runtime-spawned ``UsdGeomBasisCurves``.
        """
        if cls._usdrt_stage is None or cls._state_0 is None or cls._state_0.body_q is None:
            return
        if not getattr(cls, "_cable_registry", None) or not cls._curves_dirty:
            return
        import usdrt

        selection = cls._usdrt_stage.SelectPrims(
            require_attrs=[
                (usdrt.Sdf.ValueTypeNames.Point3fArray, "points", usdrt.Usd.Access.ReadWrite),
                (usdrt.Sdf.ValueTypeNames.UInt, cls._newton_cable_body_offset_attr, usdrt.Usd.Access.Read),
                (usdrt.Sdf.ValueTypeNames.UInt, cls._newton_cable_body_count_attr, usdrt.Usd.Access.Read),
                (usdrt.Sdf.ValueTypeNames.Float, cls._newton_cable_last_edge_length_attr, usdrt.Usd.Access.Read),
                (usdrt.Sdf.ValueTypeNames.Matrix4d, "omni:fabric:worldMatrix", usdrt.Usd.Access.Read),
            ],
            device="cpu",
        )
        if selection.GetCount() == 0:
            return

        # wp.launch requires inputs on the same device as the launch.
        if cls._cable_body_q_cpu is None or cls._cable_body_q_cpu.shape != cls._state_0.body_q.shape:
            cls._cable_body_q_cpu = wp.empty_like(cls._state_0.body_q, device="cpu")
        wp.copy(cls._cable_body_q_cpu, cls._state_0.body_q)

        wp.launch(
            _sync_cable_curve_points,
            dim=selection.GetCount(),
            inputs=[
                wp.fabricarrayarray(data=selection, attrib="points", dtype=wp.vec3f),
                wp.fabricarray(data=selection, attrib="omni:fabric:worldMatrix"),
                wp.fabricarray(data=selection, attrib=cls._newton_cable_body_offset_attr),
                wp.fabricarray(data=selection, attrib=cls._newton_cable_body_count_attr),
                wp.fabricarray(data=selection, attrib=cls._newton_cable_last_edge_length_attr),
                cls._cable_body_q_cpu,
            ],
            device="cpu",
        )
        cls._curves_dirty = False

    @classmethod
    def pre_render(cls) -> None:
        """Refresh derived Newton state, then push cable curve points to Fabric."""
        super().pre_render()
        cls.sync_curves_to_usd()

    @classmethod
    def _setup_cable_fabric_sync(cls) -> None:
        """Register each cloned cable's ``BasisCurves`` prim for Fabric point sync.

        Seeds the Fabric ``points`` array (Hydra otherwise reads an empty array on frame 0)
        and stamps the per-curve body offset / count / tail-edge length that
        :func:`_sync_cable_curve_points` reads back each render.
        """
        if cls._clone_physics_only or not getattr(cls, "_cable_registry", None):
            return

        import re

        import usdrt

        if NewtonManager._usdrt_stage is None:
            NewtonManager._usdrt_stage = get_current_stage(fabric=True)

        stage = get_current_stage()
        curves_registered = False
        for entry in cls._cable_registry:
            curve_template_path = entry.curve_prim_path or f"{entry.prim_path}/geometry/mesh"
            for inst_idx, body_offset in enumerate(entry.body_offsets):
                resolved = re.sub(r"(?<=[Ee]nv_)\.\*", str(inst_idx), curve_template_path)
                resolved = re.sub(r"\.\*", str(inst_idx), resolved)
                curve_prim = stage.GetPrimAtPath(resolved)
                if not curve_prim or not curve_prim.IsValid():
                    logger.warning("[setup_fabric_cable_sync] curve prim not found at %s", resolved)
                    continue
                usd_points = curve_prim.GetAttribute("points").Get()
                expected_points = len(entry.edges) + 1
                if usd_points is None or len(usd_points) != expected_points:
                    logger.warning(
                        "[setup_fabric_cable_sync] curve %s has %s points, expected %d; skipping.",
                        resolved,
                        0 if usd_points is None else len(usd_points),
                        expected_points,
                    )
                    continue
                fab_prim = NewtonManager._usdrt_stage.GetPrimAtPath(curve_prim.GetPath().pathString)
                xformable_prim = usdrt.Rt.Xformable(fab_prim)
                if not xformable_prim.HasWorldXform():
                    xformable_prim.SetWorldXformFromUsd()
                # Pre-seed Fabric ``points``: without this Hydra reads an empty array on frame 0.
                fab_points_attr = fab_prim.GetAttribute("points")
                if not fab_points_attr.IsValid():
                    fab_points_attr = fab_prim.CreateAttribute("points", usdrt.Sdf.ValueTypeNames.Point3fArray, True)
                fab_points_attr.Set(
                    usdrt.Vt.Vec3fArray([usdrt.Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in usd_points])
                )
                fab_prim.CreateAttribute(cls._newton_cable_body_offset_attr, usdrt.Sdf.ValueTypeNames.UInt, True)
                fab_prim.GetAttribute(cls._newton_cable_body_offset_attr).Set(int(body_offset))
                fab_prim.CreateAttribute(cls._newton_cable_body_count_attr, usdrt.Sdf.ValueTypeNames.UInt, True)
                fab_prim.GetAttribute(cls._newton_cable_body_count_attr).Set(len(entry.edges))
                fab_prim.CreateAttribute(cls._newton_cable_last_edge_length_attr, usdrt.Sdf.ValueTypeNames.Float, True)
                fab_prim.GetAttribute(cls._newton_cable_last_edge_length_attr).Set(float(entry.last_edge_length))
                curves_registered = True
        if curves_registered:
            cls._mark_curves_dirty()

    @classmethod
    def _get_deformable_ignore_paths(cls) -> list[str]:
        """Return USD prim paths to skip when calling ``builder.add_usd``.

        For each registered deformable body, both the simulation mesh (which
        carries ``UsdPhysics.CollisionAPI``) and the visual mesh are returned.
        The sim mesh must be skipped so Newton does not create a redundant
        static mesh collider alongside the particles produced by
        ``add_soft_mesh``.  The visual mesh is skipped so Newton does not
        treat it as a collider — Kit reads it directly from USD for rendering.

        Paths may contain regex patterns; Newton's ``add_usd`` matches them
        via :func:`re.match`.
        """
        paths: list[str] = []
        for entry in cls._deformable_registry:
            paths.append(entry.sim_mesh_prim_path)
            paths.append(entry.vis_mesh_prim_path)
        return paths

    @classmethod
    def start_simulation(cls) -> None:
        """Start simulation by finalizing model and initializing state.

        This function finalizes the model and initializes the simulation state.
        Note: Collision pipeline is initialized later in initialize_solver() after
        we determine whether the solver needs external collision detection.

        TODO: Subclass should not override this method, missing piece is
        having Newton bind a surface mesh to volume deformable tetrahedral mesh
        in addition to removing the deformable_registry data structure.
        """
        super().start_simulation()

        if cls._model is not None:
            _apply_model_cfg(cls._model)

        # Setup USD/Fabric sync for Kit viewport deformable rendering
        setup_registered_deformable_fabric_sync(cls)
        # Same for cables, whose BasisCurves points are rebuilt from Newton ``body_q``.
        cls._setup_cable_fabric_sync()

    @classmethod
    def instantiate_builder_from_stage(cls):
        """Create builder from USD stage with special treatment for deformable
        bodies, as these are not read from USD yet.

        Detects env Xforms (e.g. ``/World/Env_0``, ``/World/Env_1``) and builds
        each as a separate Newton world via ``begin_world``/``end_world``.
        Falls back to a flat ``add_usd`` when no env Xforms are found.

        TODO: Subclass should not override this method, once deformables
        supported on Newton import_usd, this can be unified with NewtonManager's
        implementation.
        """
        import re

        from pxr import UsdGeom

        stage = get_current_stage()
        up_axis = UsdGeom.GetStageUpAxis(stage)

        # Scan /World children for env-like Xforms (Env_0, env_1, ...)
        env_pattern = re.compile(r"^[Ee]nv_(\d+)$")
        world_prim = stage.GetPrimAtPath("/World")
        env_paths: list[tuple[int, str]] = []
        if world_prim and world_prim.IsValid():
            for child in world_prim.GetChildren():
                m = env_pattern.match(child.GetName())
                if m:
                    env_paths.append((int(m.group(1)), child.GetPath().pathString))
        env_paths.sort(key=lambda x: x[0])

        builder = cls.create_builder(up_axis=up_axis)

        schema_resolvers = [SchemaResolverNewton(), SchemaResolverPhysx()]

        # Deformable sim/visual mesh paths must be skipped by ``add_usd``
        # so they don't get duplicated as static colliders.
        deformable_ignore_paths = cls._get_deformable_ignore_paths()

        if not env_paths:
            # No env Xforms — flat loading
            builder.add_usd(stage, ignore_paths=deformable_ignore_paths, schema_resolvers=schema_resolvers)

            # Add deformable bodies from the registry (single world at origin).
            for entry in cls._deformable_registry:
                add_deformable_entry_to_builder(builder, entry, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            # Cables and their attachments are built by the same per-world contract.
            add_registered_cables_to_builder(builder, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
            apply_cable_attachments_to_builder(builder, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        else:
            # Load everything except the env subtrees (ground plane, lights, etc.)
            ignore_paths = [path for _, path in env_paths] + deformable_ignore_paths
            builder.add_usd(stage, ignore_paths=ignore_paths, schema_resolvers=schema_resolvers)

            # Build a prototype from the first env (all envs assumed identical)
            _, proto_path = env_paths[0]
            proto = cls.create_builder(up_axis=up_axis)
            proto.add_usd(
                stage,
                root_path=proto_path,
                ignore_paths=deformable_ignore_paths,
                schema_resolvers=schema_resolvers,
            )

            # Inject registered sites into the proto before replication
            global_sites, proto_sites, world_sites = cls._cl_inject_sites(builder, {proto_path: proto})
            global_site_map: dict[str, tuple[int, None]] = {label: (idx, None) for label, idx in global_sites.items()}
            num_worlds = len(env_paths)
            local_site_map: dict[str, list[list[int]]] = {}
            site_entries = proto_sites.get(id(proto), {})

            # Add each env as a separate Newton world
            xform_cache = UsdGeom.XformCache()
            for col, (_, env_path) in enumerate(env_paths):
                builder.begin_world()
                offset = builder.shape_count
                world_xform = xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(env_path))
                translation = world_xform.ExtractTranslation()
                rotation = world_xform.ExtractRotationQuat()
                pos = (translation[0], translation[1], translation[2])
                quat = (
                    rotation.GetImaginary()[0],
                    rotation.GetImaginary()[1],
                    rotation.GetImaginary()[2],
                    rotation.GetReal(),
                )
                env_xform = wp.transform(pos, quat)
                builder.add_builder(proto, xform=env_xform)
                for label, xform in world_sites.items():
                    if label not in local_site_map:
                        local_site_map[label] = [[] for _ in range(num_worlds)]
                    site_idx = builder.add_site(body=-1, xform=wp.transform_multiply(env_xform, xform), label=label)
                    local_site_map[label][col].append(site_idx)
                for label, proto_shape_indices in site_entries.items():
                    if label not in local_site_map:
                        local_site_map[label] = [[] for _ in range(num_worlds)]
                    for proto_shape_idx in proto_shape_indices:
                        local_site_map[label][col].append(offset + proto_shape_idx)

                # Add deformable bodies from the registry into this world.
                for entry in cls._deformable_registry:
                    add_deformable_entry_to_builder(builder, entry, col, list(pos), quat)
                # Cables must be added before their attachments, which weld cable
                # segments to bodies already present in this world.
                add_registered_cables_to_builder(builder, col, list(pos), list(quat))
                apply_cable_attachments_to_builder(builder, col, list(pos), list(quat))

                builder.end_world()

            NewtonManager._cl_site_index_map = {
                **global_site_map,
                **{label: (None, per_world) for label, per_world in local_site_map.items()},
            }
            NewtonManager._num_envs = len(env_paths)

        # Coloring is handled for every VBD scene in _prepare_builder_for_finalize, which
        # start_simulation runs on this builder just before ModelBuilder.finalize.

        cls.set_builder(builder)

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        """Graph-color the builder before finalization.

        VBD requires a coloring for everything it integrates -- particles *and* rigid
        bodies -- and ``SolverVBD`` raises if ``model.body_color_groups`` is empty while
        rigid bodies are present. Coloring here (rather than from an asset-specific hook)
        covers every VBD scene regardless of which assets populate it: a cable-only scene,
        a rigid-plug-only coupler entry, and a volume deformable all need it. This runs on
        both builder routes -- USD-stage instantiation and cloner replication -- because
        ``start_simulation`` invokes it immediately before ``ModelBuilder.finalize``.

        Safe without particles: ``color()`` skips particle coloring when
        ``particle_count == 0``.

        Args:
            builder: The Newton ``ModelBuilder`` about to be finalized.
        """
        super()._prepare_builder_for_finalize(builder)
        builder.color()

    @classmethod
    def _create_solver(cls, model: Model, solver_cfg: VBDSolverCfg) -> SolverVBD:
        """Construct the configured VBD solver.

        Args:
            model: The Newton model (or coupled-entry model view) the solver integrates.
            solver_cfg: The VBD solver configuration.

        Returns:
            The constructed :class:`newton.solvers.SolverVBD`.
        """
        solver = SolverVBD(model, **cls._filter_solver_kwargs(SolverVBD, solver_cfg))
        # Newton's ``SolverVBD._init_particle_system`` early-returns when the model owns no
        # particles, leaving the self-contact settings unset, but ``rebuild_bvh`` reads
        # ``particle_enable_self_contact`` unconditionally. A VBD coupler entry that owns only
        # rigid bodies (e.g. a cable/plug scene with no deformable) therefore raises
        # ``AttributeError`` on the first solver reset. Seed the flag so those paths no-op.
        # TODO: Remove once Newton guards rebuild_bvh on ``model.particle_count``.
        if not hasattr(solver, "particle_enable_self_contact"):
            solver.particle_enable_self_contact = False
        return solver

    @classmethod
    def _build_solver(cls, model: Model, solver_cfg: VBDSolverCfg) -> None:
        """Construct :class:`SolverVBD` and populate the base-class slots.

        VBD always uses Newton's :class:`CollisionPipeline` and steps with
        separate input/output states, so the flags are fixed.
        """
        NewtonManager._solver = cls._create_solver(model, solver_cfg)
        NewtonManager._use_single_state = False
        NewtonManager._needs_collision_pipeline = True

    @classmethod
    def _simulate_physics_only(cls) -> None:
        # Rebuild BVH once per step for solvers that require it (e.g. VBD cloth).
        if hasattr(cls._solver, "rebuild_bvh"):
            cls._solver.rebuild_bvh(cls._state_0)
        super()._simulate_physics_only()
