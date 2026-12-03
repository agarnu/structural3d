# Changelog

All notable changes to this library are listed here, newest first.

**Versions.** Until 1.0, a change to the scene record's schema (`crane-scene/1`, `crane-element/1`)
or to the answer shape of `structural3d.tool` bumps the minor version (0.1 → 0.2); anything else
bumps the patch version. From 1.0, the tool's answer shape is frozen under semantic versioning: a
change that breaks it is a new major version. Each release is tagged `vX.Y.Z`.

## 0.1.0 (2026-12-03)

The first public version.

- **The library:** a scene record (`crane-scene/1`) of things, posed figures and cameras in any
  number of dimensions, validated with every problem said in words; projection through pinhole,
  fisheye, panoramic and composite cameras to a page record (`crane-element/1`) of boxes and
  joints; named poses for an eighteen-joint figure; cameras from vanishing points (by design, or
  fitted to measured points) and from line segments; a picture's joints and depth turned back into
  a scene (camera, ground, posed figures, the ambiguous limbs listed with their other reading);
  floors, walls and objects from a metric point map; meshes of a figure as GLB, STL or OBJ (separate
  shells, one welded surface, or a skinned surface bound in an A-pose), coloured from one picture.
- **The tool door for agents:** `structural3d.tool.call` with fourteen operations and one answer
  shape, a command line (`structural3d call`), and a Model Context Protocol stdio server
  (`structural3d mcp`), as fourteen tools or one.
- **Measured with agents:** frontier-lab agents and small open-weight models used the tool from
  its own `help` alone (`docs/integrations.md`).
- Known limits are in `docs/limits.md`.
