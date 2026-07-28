Added
^^^^^

* Added the :mod:`isaaclab_contrib.cable` sub-package with ``CableObject``,
  ``CableObjectCfg``, and ``CableAttachmentCfg`` for simulating 1D rods under the Newton VBD
  solver, including fixed-joint attachments to rigid bodies on other assets.
* Added ``rigid_avbd_beta`` to :class:`~isaaclab_contrib.deformable.VBDSolverCfg`, exposing
  Newton's per-iteration AVBD penalty-stiffness ramp rate.

Fixed
^^^^^

* Fixed ``SolverVBD`` failing with ``model.body_color_groups is empty`` for VBD scenes
  containing no deformable. Graph coloring now runs for every VBD scene from
  ``NewtonVBDManager._prepare_builder_for_finalize`` instead of from asset-specific hooks,
  so cable-only and rigid-only coupler entries are colored on both the USD-stage and
  replication builder paths.
