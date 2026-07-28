Added
^^^^^

* Added :class:`~isaaclab.sim.spawners.shapes.CableCfg` and
  :func:`~isaaclab.sim.spawners.shapes.spawn_cable` for authoring 1D cable / rod prims as
  ``UsdGeomBasisCurves``. Cables are Newton-only; the spawner raises ``RuntimeError`` on
  other physics backends.
