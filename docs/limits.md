# Limits

What the library measurably does not do. The numbers are from its own test batteries and from runs
on real generated pictures; they describe this version.

## By design

- **Structure only.** Boxes, joints, wireframes, simple meshes. No picture is rendered.
- **No perception.** Joints, depth and lines come from models the caller runs.
- **No hidden-line removal** in drawings. A box seen through a curved lens is outlined by its
  projected corners and edges, not by its true curved silhouette.

## The figure

- A jointed mannequin of eighteen joints with average proportions unless a fit measures them. No
  clothes, hair, fingers, toes or face; no spine bend; no shoulder shrug; fixed shoulder and hip
  joints. Loose clothing, long hair and held objects read as body.
- The average figure's limb lengths and joint heights are those of the standard anthropometric
  table (Drillis and Contini, as reproduced by Winter), checked against reproductions of it. A
  pose detector does not mark the table's landmarks: fitted to ten real pictures with depth, the
  figure wants a torso about 5 % longer and shoulders and hips about 5 % narrower than its
  defaults, with a spread from picture to picture several times larger than that. The proportions
  can be given, and a fit with depth measures them per figure.
- A pose detector cannot tell left limbs from right in a pure profile, so `left_is` is absent there.

## A picture back to a scene

- **Joints alone leave depth open.** Each limb tilts toward the viewer or away and both draw the
  same picture. The first reading had every segment right in 3 of 100 synthetic scenes. A clean
  metric point map: 74 of 100. A moderately noisy one: 69. Relative depth: 28.
- **On real generated pictures with a point map** (ten single figures): the fitted body parts sat a
  median 3.7 cm from the map; 21 % of parts were more than 10 cm off, mostly clothing. One low-angle
  picture still fits badly.
- **The ground is the dominant level surface.** In a waist-up picture behind a counter that is the
  counter top. It was flagged unreliable in 3 of 4 such pictures and not flagged in one.
- **A camera from lines** has no outright failure on clean synthetic architecture. On four similar
  renders of a person it gave focal lengths of 517, 769, 1597 and 3151 pixels. It reports
  `reliable: false` in such cases; believe it.
- **Metric scale is loose** on generated pictures (fitted heights from 1.3 to 2.6 m).

## Several people

- Each person is fitted alone. Who hides whom is not reasoned about.
- Detectors stitch joints of neighbours together in a crowd and return back-row heads with a
  handful of joints. Such detections are reported as `rejected` with the reason and are not fitted.
  On sixteen multi-person pictures the triage cut fits that were physically absurd from 15 to 1.
- A person who differs from the group only by look, not by pose, is not found as the main one.
  Pass an intent (a box around the person meant) through the library's `scene_people` module.

## Surfaces and objects

- Planes and oriented boxes. No categories: a train and a bench are both "an object".
- Curved things come out as several planes or one box. Two touching objects at one depth are one.
  Clutter with no plane holding 1.5 % of the picture (dense shelving) is missed.
- The far side of an object is not recovered: its mesh is the seen relief closed flat behind.

## Meshes

- `figure_mesh` with `surface: "shells"` (the default) gives separate closed shells that overlap at
  the joints: good for viewing and for layout, not one printable surface. Its skin is rigid (each
  vertex follows one body part) and it is bound in the fitted pose, so bending a joint in an engine
  tears it at the part borders. A picture is baked into a texture image; the unseen side's texture
  is mirrored from the seen side (a face is mirrored onto the back of the head), and baked textures
  use 36 to 46 % of the texture square.
- `surface: "welded"` is ONE closed surface in the scene's pose, made in numpy (surface nets on the
  exact signed distance of the solids' union, a 1.2 cm fillet at the joints). `surface: "rigged"`
  is the same surface welded in an A-pose rest, smooth-skinned (four weights per vertex) and bound
  there. On all 17 named poses and statures from 1.50 to 1.94 m: one closed surface, genus 0; 0 to
  6.4 % of faces fold when it is re-posed into the scene's pose (linear blend skinning). 1 to 9 s
  per figure at the default 1 cm grid.
- A welded or rigged surface has cylindrical UVs, not a texture atlas. A picture colours it **per
  vertex** instead (glTF `COLOR_0`; the OBJ's `v x y z r g b`; STL carries no colour), about 1 cm
  apart. A vertex reads the picture only when it faces the camera, is not hidden by the surface
  itself and is not on its outline: about a third of the vertices for one picture (32 % on the real
  picture measured). The rest are filled from their seen neighbours, and the answer says how many.
  On a picture drawn from known colours, seen vertices come back within 1/255 on average; filled
  ones are a guess (median error 8 to 9/255 on a smooth colour field, much more on a figure whose
  back differs from its front). Where the fitted mannequin is off the real silhouette, vertices read
  what is beside the person: on the real picture measured, 67 % of the seen vertices land on the
  person by an independent depth mask. The picture's lighting is baked in.
- The texture-atlas and normal-map path for the single surface (UV unwrap, normal bake) still runs
  outside this library: the measured runs used ComfyUI's `UnwrapMesh` and `BakeNormalMapFromMesh`.
  It is not behind the tool door, which loads no model, starts no process and opens no connection.
  `structural3d.scene_bake` is where such a baker plugs in: `register(name, fn, network=True)`,
  then `bake(surface, picture, camera, method=name)`. Its output is checked against the same
  contract as the built-in one, and the tool door refuses any baker marked `network`.
- Still short of a game asset: the back is filled, not seen; clothes and hair are not geometry;
  there are no levels of detail, no finger joints and no face rig; heights from one picture range
  from 1.4 to 2.4 m.
- Import into a game engine or a 3D editor has not been tested; GLB files were checked in a web
  glTF viewer and by reading them back.

## The kernel

- Rotations are exact to about 6e-15 in two to eight dimensions.
- `camera_from_vanishing_points` (the operation) fits the nearest camera to measured vanishing
  points and says how far it moved each one. Rotation error on simulated measurements, median /
  95th percentile: 0.07° / 0.14° at 2 px of noise, 0.36° / 0.78° at 10 px, 1.05° / 2.25° at 30 px.
  With `exact: true` it is a construction and refuses points that do not agree to rounding.
- `vanishing_points` returns very large finite numbers, not infinity, for an axis parallel to the
  picture only to rounding.
- A picture point outside a lens's own reach has no line of sight: the answer is `nan`, in both
  directions.
