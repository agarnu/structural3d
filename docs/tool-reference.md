# Tool reference

Generated from `structural3d.tool.OPS` by `tools/gen_docs.py`. Do not edit by hand.

Call an operation with `tool.call(op, params, root=...)`, `structural3d call OP PARAMS`, or through the
protocol server. The answer's shape, the error kinds, the file rule and the conventions (pixels, metres,
joint names, yaw) are in `help {"topic": "conventions"}` and in the README.

Catalogue size as tool definitions: 16817 characters for one tool per operation, 2236 for the single-tool form.

## help

What this tool does; a reference for one operation or one subject.

Start here. `overview` lists the operations and the subjects; `scene` is the reference for writing a scene record.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `topic` | string |  | overview (default), conventions, limits, an operation name, or a library subject |

## versions

The versions in use, and which optional packages are present.

Use it to check an installation.

No parameters.

## scene_check

Check a scene record: every problem, in words.

A scene is a JSON record: nodes (shapes placed and turned), cameras, views. This says whether it is valid and lists every problem with the place it was found and the fix. `ok` only says the check ran: the verdict is `result.valid`. To write a scene, read help topic scene_json first.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `scene` | object or string | required | a scene record, or the path of its JSON file |

## scene_project

A scene through one of its cameras: a box per thing, joints per figure, far to near.

Returns the elements in paint order with their boxes in picture pixels (y down), and for a figure what the camera sees of it: facing, where its own left lands, what the head shows, which parts are hidden. The summary is a table.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `scene` | object or string | required | a scene record, or the path of its JSON file |
| `view` | string |  | a camera or view id (default: the first) |
| `size` | array |  | draw at this [width, height] instead of the camera's own |
| `keypoints` | boolean |  | include each figure's joints (default true) |
| `save_record` | string |  | write the LAYOUT (the page record a renderer takes as its layout, every field) to this path |
| `svg` | string |  | also write a wireframe drawing to this path |
| `png` | string |  | also write a drawing to this path (needs Pillow) |

## figure_poses

The named poses; or one pose as a figure shape to put into a scene.

Without `pose`: every pose with a one-line description. With it: the shape record for a scene node, and warnings about directions a body cannot take.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `pose` | string |  | a pose name; leave out to list them all |
| `stature` | number |  | height in metres (default 1.75) |
| `overrides` | object |  | joint directions to change, e.g. {"l_elbow": [0.1, -0.2, 1]} (help topic: poses) |

## figure_view

A posed figure seen from a chosen side, landing in a box of a page: boxes, joints, words.

The layout operation. The viewpoint is kept and only the picture's scale and centre change, so the figure lands in the slot exactly and its perspective is the one you asked for. The answer holds the element (box, joints, head size), the figure's facing and which parts are hidden, and one sentence describing the view for a caption.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `scene` | object or string |  | a scene holding the figure (or use `pose`) |
| `node` | string |  | the node to use (default: the scene's only figure) |
| `pose` | string |  | a named pose instead of a scene (figure_poses lists them); default stand |
| `stature` | number |  | with `pose`: height in metres |
| `overrides` | object |  | with `pose`: joint directions to change |
| `caption` | string |  | with `pose`: what the figure is, carried onto its element |
| `parts` | object |  | with `pose`: captions per body part, e.g. {"head": "..."} |
| `slot` | array |  | [x0, y0, x1, y1] on the page where the figure must land (default: the page inset 5 %) |
| `frame` | array |  | the page's [width, height] (default [832, 1216]) |
| `yaw` | number |  | where the viewer stands, in degrees: 0 front, 90 the figure's own left side, 180 behind, 270 its own right side; three-quarter = the diagonals: 45/315 three-quarter front, 135/225 three-quarter behind |
| `pitch` | number |  | degrees above level |
| `distance` | number |  | how near the viewer stands (sets the perspective); default: far enough to fill the slot |
| `fov` | number |  | field of view in degrees (default 40) |
| `lens` | string |  | gnomonic (pinhole, default), equidistant (fisheye), and others (help topic: kernel) |
| `align` | string: bottom, centre, center, top, left, right |  | where in the slot (default bottom: standing on its lower edge) |
| `fill` | number |  | share of the slot to fill (default 1.0) |
| `save_scene` | string |  | write the 3D scene with its new camera to this path (a scene record, NOT a layout) |
| `save_record` | string |  | write the LAYOUT (the page record {"elements": [...]} a renderer takes as its layout) to this path |
| `png` | string |  | also write a drawing to this path (needs Pillow) |

## turnaround

One figure from several sides: what each view shows and hides.

Every view's elements carry the same entity id, so one thing can be followed round. Use it for character sheets and to choose a viewpoint before figure_view.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `scene` | object or string |  | a scene holding the figure (or use `pose`) |
| `node` | string |  | the node to use (default: the scene's only figure) |
| `pose` | string |  | a named pose instead of a scene (figure_poses lists them); default stand |
| `stature` | number |  | with `pose`: height in metres |
| `overrides` | object |  | with `pose`: joint directions to change |
| `yaws` | array |  | viewer positions in degrees (default every 45) |
| `pitch` | number |  | degrees above level (default 10) |
| `size` | array |  | each view's [width, height] (default [832, 1216]) |
| `keypoints` | boolean |  | include the joints of every view (default false) |
| `png` | string |  | also write a contact sheet of the views to this path (needs Pillow) |

## camera_from_lines

The camera of a picture from its straight line segments.

Finds up to three families of converging lines and the camera they imply. Read `reliable` and the cautions: on pictures of people and of nature it is usually not reliable, and a point map is the better source.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `segments` | array or string | required | [[x0, y0, x1, y1], ...] in pixels, or the path of that JSON; at least 8 |
| `size` | array | required | the picture's [width, height] in pixels |
| `fov_hint` | number |  | a field of view to fall back on when the lines cannot fix it |
| `seed` | integer |  | for the random search (default 0) |

## camera_from_vanishing_points

A camera from where the vanishing points are: one-, two- or three-point perspective by design or by measurement.

The artist's set-up run backwards: decide where the vanishing points go and get the camera that draws that perspective. World axes: x to the right, y up, z toward a front viewer; "-z" is the far end of the depth axis. An axis given as null (verticals that stay vertical) puts the principal point ON the line through the other two points, wherever the picture's middle is. Points read off a picture never agree exactly, so by default the nearest camera is fitted and the answer says how far each point was moved. For the camera of a photograph prefer picture_to_scene with a point map, or camera_from_lines.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `vanishing` | object | required | {"+x": [x, y], "-z": [x, y], "y": null}: for each world axis, the picture point where lines running toward that end of it converge; null when they stay parallel on the page. All three axes, each once |
| `size` | array | required | the picture's [width, height] in pixels |
| `center` | array |  | the principal point [x, y], when known (default: the middle of the picture) |
| `f` | number |  | the focal length in pixels, when known (one-point perspective needs it) |
| `exact` | boolean |  | true: refuse unless the points agree exactly (a construction). Default false: the nearest camera, with what it cost |
| `eye` | array |  | where the eye is [x, y, z] (default: framing the scene's things when `scene` is given, else the origin); or give target and distance |
| `target` | array |  | a world point to look at, with `distance` |
| `distance` | number |  | how far the eye is from `target` |
| `id` | string |  | the camera's id (default vanishing) |
| `scene` | object or string |  | a scene to add the camera to (optional) |
| `save_scene` | string |  | with `scene`: where to write it (default out/scene_with_camera.json) |

## picture_to_scene

Joints (and depth) read from a picture -> a scene: camera, ground, posed figures.

You run the detector and the depth model; this turns their output into a scene. One person: a full fit. Several: each is judged main, crowd or rejected, with the reason. The answer says where the camera and ground came from, how far each fitted figure is from its joints (in head heights), and which limbs could be read two ways. The scene is written to a file; pass its path to figure_view, turnaround, scene_project or figure_mesh.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `size` | array | required | the picture's [width, height] in pixels |
| `people` | array or object or string |  | [{"keypoints": {"nose": [x, y], ...}}, ...] or the path of that JSON |
| `openpose` | object or array or string |  | instead of `people`: an OpenPose-format detector output, or its path |
| `points` | string or array |  | the picture's point map: a .npy/.npz file, (H, W, 3) metres in the camera's frame (optional; without it depth is a choice) |
| `nearness` | string or array |  | a relative depth map (H, W), larger = nearer, when there is no point map |
| `segments` | array or string |  | line segments, for a camera when there is no point map |
| `fov` | number |  | the field of view across the longer side, if known |
| `flip` | array |  | one person only: names from a previous answer's `ambiguous`, to read those segments the other way in depth. A segment is named by the joint it starts at: l_elbow is the left forearm, l_hip the left thigh |
| `save_scene` | string |  | where to write the scene (default out/picture_scene.json) |

## picture_surfaces

Planes and objects of a picture from its point map.

Floors, walls and table tops as planes with their extents; what stands off them as oriented boxes. Camera frame, metres.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `points` | string or array | required | the picture's point map: a .npy/.npz file, (H, W, 3) metres in the camera's frame |
| `exclude` | string or array |  | an (H, W) mask of pixels to leave out (people) |
| `up` | array |  | the up direction in the camera's frame, if known (default: found from the ground) |
| `step` | integer |  | use every n-th pixel (default 4) |
| `seed` | integer |  | for the random search (default 0) |

## figure_mesh

A figure of a scene as a mesh file (GLB, STL, OBJ), optionally textured from the picture.

The figure as simple solids with a skeleton, readable by a glTF viewer; surface "rigged" welds it into one closed surface bound in an A-pose with smooth skin weights. A mannequin, not a character model: see help topic limits.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `scene` | object or string | required | a scene record, or the path of its JSON file |
| `node` | string |  | the node to use (default: the scene's only figure) |
| `view` | string |  | with `picture`: the camera that took it (default: the first) |
| `picture` | string |  | a PNG taken by the scene's camera (`view`) to colour the mesh from: shells get a texture image; welded and rigged get a colour per vertex (glTF COLOR_0) |
| `formats` | array |  | any of glb, stl, obj (default [glb]) |
| `out_dir` | string |  | where to write (default out) |
| `name` | string |  | file name stem (default: the node id) |
| `detail` | integer |  | mesh density (default 16) |
| `build` | number |  | girth factor (default 1.0) |
| `surface` | string: shells, welded, rigged |  | shells (default): one closed shell per body part, overlapping; welded: ONE closed surface in the scene's pose; rigged: one closed surface in an A-pose rest with smooth skin weights (a game-engine asset) |
| `voxel` | number |  | welded/rigged: grid step in metres (default 0.01) |
| `texture_size` | integer |  | texture side in pixels (default 1024) |

## adherence

Does a picture's detected pose match the planned one: a score in head heights.

Compares joint by joint, scaled by the planned head size, so the score does not depend on how large the figure is drawn.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `plan` | object or string | required | the planned element (from figure_view or scene_project), a record holding it, or its path |
| `element` | string |  | which element of the record, when it holds several figures |
| `found` | object or string | required | the joints a detector found: {"nose": [x, y], ...} or the path of that JSON |

## measure_data

A table of numbers as points: variance by direction against a shuffled control, hull volume.

The same camera machinery, pointed at data. The shuffled control is what the same numbers give when the columns are unrelated.

| Parameter | Type | | Meaning |
|---|---|---|---|
| `rows` | array or string | required | the table: rows of numbers, or a .npy/.npz/.json path |
| `standardize` | boolean |  | scale every column to unit variance first |
| `hull` | boolean |  | also the convex hull's volume in the first three directions |
| `save_points` | string |  | write the rows as 2D picture points (first two directions) to this path |
| `size` | array |  | with save_points: the picture's size (default [800, 800]) |
| `seed` | integer |  | for the shuffled control (default 0) |
