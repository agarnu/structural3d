# Third-party notices

This package contains no third-party code, no model weights and no data from a third party. It
downloads nothing. What follows is what it depends on at run time, and what it is commonly used
beside. Every licence named here was re-read at its project's own source (its repository's licence
file, or its package metadata) on 2026-12-01. A licence can change between versions: read it again
for the version you install.

The published methods and values the library implements (vanishing-point calibration, lens models,
the anthropometric table behind the average figure, and others) are credited in
`docs/references.md`. Please keep those credits, and cite them where you rely on them.

## Required at run time (installed by pip, not bundled)

| Package | Used for | Licence |
|---|---|---|
| numpy | arrays and linear algebra everywhere except the scene record and the pose tables | BSD-3-Clause (its wheels also bundle parts under 0BSD, MIT, Zlib and CC0-1.0, as its package metadata declares) |
| scipy | least-squares fits (`scene_lift`, `scene_fit`), convex hulls (`scene_nd.measure.hull`) | BSD-3-Clause |

## Optional at run time

| Package | Used for | Licence |
|---|---|---|
| Pillow | PNG drawings (`scene_project.to_png`, `scene_layout.overlay`, `scene_layout.sheet`). SVG output and the PNG files written by `scene_mesh` need nothing. | MIT-CMU (the identifier in its current package metadata) |

## Formats and conventions this library reads and writes

No code of these projects is included. The names are used to say what form the data has.

- **OpenPose's 18-keypoint body joint names and its JSON output format.** OpenPose calls this body
  model COCO (`COCO_18`); this library calls it BODY-18. The library names a figure's joints as that
  convention does and can read a detector's output written in that format. Any detector that gives
  the same joints can be used. OpenPose itself is distributed under its own licence: noncommercial
  research use by academic or non-profit organisations only, with derivatives owned by its licensor.
  Other detectors that write the same format have other licences (DWPose, for one, is Apache-2.0).
  The choice of detector, and its licence, is the user's.
- **A metric point map in the camera's frame**, as the MoGe family of models gives it (MoGe and
  MoGe-2, by Ruicheng Wang and co-authors, Microsoft Research). MoGe's own code is under the MIT
  License, except the DINOv2 code it carries, which is Apache-2.0; its published weights are marked
  MIT. The library was developed and measured against MoGe-2's output. It contains no MoGe code and
  loads no MoGe weights.
- **glTF 2.0 binary (GLB), STL, Wavefront OBJ, PNG.** Written by this library's own code.
- **The Model Context Protocol.** `mcp_stdio.py` is this library's own implementation of the
  protocol's stdio transport from its public specification.

## Components that carry a licence the user must accept

None is bundled, fetched or required. `optional-components.json` lists the outside components the
library can be used with, what each buys, and what the library does without it.
