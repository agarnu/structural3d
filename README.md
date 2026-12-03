# structural3d

**Structure, not appearance.** structural3d is a small geometry library with one tool door for
language-model agents. It tells you where things are in a 3D world, how they are turned, what a
camera sees of them and what hides what. It also works the other way round: it takes the joints
and depth that other models read from a picture and turns them into a scene you can rotate, view
from behind and export as a mesh.

Here is the kind of question it is for. An agent has to place a figure, choose a viewpoint, work
out which is the figure's own left hand in a three-quarter back view, or check whether a generated
picture followed its plan. It should not do trigonometry in prose. It should call a tool that
computes the answer and says how sure it is.

What it does **not** do: it renders no picture, loads no model, opens no network connection and
starts no process. Image generators, pose detectors and depth models stay yours. This library is
the geometry between them.

- **Licence:** MIT (`LICENSE`).
- **Citing:** `CITATION.cff` for the library, `docs/references.md` for the methods it builds on.
- **Status:** 0.1.0, the first public version. See [Frontier](#frontier-what-is-being-worked-on-and-what-is-unresolved).

## Contents

- [Install](#install)
- [What it does, in four calls](#what-it-does-in-four-calls)
- [Plugging it into a harness](#plugging-it-into-a-harness)
- [The operations](#the-operations)
- [Every answer has the same shape](#every-answer-has-the-same-shape)
- [You bring the perception](#you-bring-the-perception)
- [Frontier: what is being worked on, and what is unresolved](#frontier-what-is-being-worked-on-and-what-is-unresolved)
- [Citing](#citing)
- [Development](#development)

## Install

```
pip install .            # numpy and scipy
pip install ".[draw]"    # also Pillow, for PNG drawings (SVG and meshes need nothing extra)
structural3d selftest    # a short end-to-end check of this installation
```

Python 3.10 or newer. Tested with numpy 1.24 and 2.5, scipy 1.10 and 1.18, on Linux.

## What it does, in four calls

Every example below is a real command, and the outputs shown are real outputs, shortened. A test
runs every `structural3d call` line in this file, in order and in one working directory.

**1. A posed figure seen from a chosen side, landing in a box of a page.** This one waves, seen
from behind and a little above, in a slot of an 832 x 1216 page:

```
structural3d call figure_view '{"pose": "wave", "yaw": 150, "pitch": 5, "slot": [116, 96, 716, 1160], "frame": [832, 1216], "save_scene": "guard.json"}'
```

```json
{"ok": true, "op": "figure_view",
 "summary": "figure  skeleton  x 207.3- 624.7  y 96.0- 1160.0  depth 2.247  facing: away from the viewer; left_is: picture left; head_shows: back; hidden: nose, r_eye, l_eye, r_ear; foreshortened: r_upper_arm\nSeen from behind, the back of the head toward the viewer. The arm on the picture's right points toward the picture's right and away from the viewer, its forearm up.",
 "result": {"elements": [{"id": "figure", "kind": "skeleton", "bbox": [207.3, 96.0, 624.7, 1160.0],
                          "figure": {"facing": "away from the viewer", "left_is": "picture left", "head_shows": "back",
                                     "hidden": ["nose", "r_eye", "l_eye", "r_ear"], "foreshortened": ["r_upper_arm"]},
                          "head_size": 119.7, "keypoints": {"nose": [331.1, 267.0], "neck": [355.9, 343.7], "...": "..."}}],
            "pose_words": "Seen from behind, the back of the head toward the viewer. ..."},
 "files": [{"path": "guard.json", "kind": "scene", "bytes": 521}],
 "cautions": ["figure 'figure': r_upper_arm point(s) toward or away from the viewer, so pose_text is false: ..."],
 "assumed": []}
```

The box and the joints are a layout: pass them to any generator that takes boxes or keypoints. The
sentence is for a caption. It is computed in 3D, so it stays right when a limb points at the viewer.

**2. The same figure, followed round.** The scene was written to `guard.json`, and every other
operation takes that path:

```
structural3d call turnaround '{"scene": "guard.json", "yaws": [0, 90, 180, 270]}'
```

```
yaw     0  facing: toward the viewer; left_is: picture right; head_shows: face; hidden: -
yaw    90  facing: side-on; left_is: None; head_shows: left profile; hidden: r_shoulder, r_wrist, r_hip, r_eye, r_ear
yaw   180  facing: away from the viewer; left_is: picture left; head_shows: back; hidden: nose, r_eye, l_eye
yaw   270  facing: side-on; left_is: None; head_shows: right profile; hidden: l_shoulder, l_elbow, l_wrist, l_hip, l_eye, l_ear
```

```
structural3d call figure_mesh '{"scene": "guard.json"}'
```

```
4254 vertices, 7104 triangles, watertight: True, 1.9 m from lowest to highest point (the posed figure's extent, not its stature)
wrote out/figure.glb
cautions: the parts are separate closed shells that overlap at the joints: fine for viewing, not one printable surface
assumed:  the body is a mannequin of simple solids fitted to the joints (hands and feet are plain blocks): no clothes, hair, fingers or face
```

**3. A picture's joints back into a scene.** You run the pose detector; this fits a figure to what
it found. With joints alone the camera is assumed, and the answer says so:

```
structural3d call picture_to_scene '{"size": [832, 1216], "people": [{"keypoints": {"nose": [420, 210], "neck": [418, 290], "r_shoulder": [350, 295], "r_elbow": [330, 420], "r_wrist": [325, 540], "l_shoulder": [486, 295], "l_elbow": [505, 420], "l_wrist": [512, 540], "r_hip": [380, 590], "r_knee": [375, 800], "r_ankle": [372, 1010], "l_hip": [455, 590], "l_knee": [460, 800], "l_ankle": [465, 1010]}}]}'
```

```
camera from assumed: fov 35.39, pitch 16.81, height above the ground not measured | reliable: False
ground: feet
figure: facing toward the viewer, stature 1.75 (default), off its joints 0.004 head, depth read from: nothing (no depth was given), ambiguous: l_shoulder, l_elbow, l_hip, r_hip
each ambiguous segment could tilt toward the viewer or away and draw the same picture. To read some the other way, call picture_to_scene again with the same input and "flip": [segment names]; ...
scene written to out/picture_scene.json
```

Pass a metric point map (`"points": "map.npy"`) and the camera, the ground and most limb depths
are measured instead of assumed.

**4. A perspective set up by its vanishing points.** This is the artist's set-up run backwards. A
two-point street scene on a 1024 x 768 picture, with the verticals kept vertical:

```
structural3d call camera_from_vanishing_points '{"vanishing": {"+x": [1400, 380], "-z": [-300, 380], "y": null}, "size": [1024, 768]}'
```

```
two-point perspective: f 849.15 (62.18 degrees across the width), principal point [512.0, 380.0] from size, moved 4.0 picture units onto the line through the two vanishing points
```

**When something is wrong**, the answer says what and how to fix it. The hint is written for the
model to act on at its next call:

```
$ structural3d call figure_view '{"pose": "wave", "yaww": 150}'
{"ok": false, "op": "figure_view", "version": "0.1.0", "error": {"kind": "bad_params",
 "message": "figure_view has no parameter 'yaww'", "hint": "did you mean yaw? its parameters: scene, node, pose, ..."}}
```

`examples/` holds ten runnable Python scripts, from a first scene to a picture turned into a mesh.

## Plugging it into a harness

There is one door, `structural3d.tool.call(op, params, root)`. It never raises and always returns
one JSON object. Everything below is a way of reaching it. Pick the one your harness already
speaks.

### A. Model Context Protocol (stdio)

Most MCP clients take a server entry of this shape. Put it in your client's MCP configuration (for
example a project's `.mcp.json`, or the desktop app's server list):

```json
{"mcpServers": {"structural3d": {"command": "structural3d", "args": ["mcp", "--root", "/path/to/workdir"]}}}
```

- `--root` is the only directory the tool reads or writes. Give each project or job its own.
- Add `"--mode", "single"` to expose ONE tool named `s3d`, which takes `{"op": ..., "params": {...}}`,
  instead of fourteen tools named `s3d_<op>`. See "one tool or fourteen" below.
- If `structural3d` is not on the client's `PATH` (a virtual environment, say), give the full path
  of that environment's `structural3d`, or `"command": "/path/to/venv/bin/python", "args": ["-m",
  "structural3d", "mcp", ...]`.
- The server uses the standard library only. It answers the stateless protocol revision
  (2026-07-28) and the earlier handshake revisions (2024-11-05 to 2025-11-25). A failed operation
  comes back inside the result with `isError: true`, so the model can read it. The full answer is
  in `structuredContent`; the text content is the summary followed by every caution and assumption.

To check it by hand, without a client:

```
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}' \
              '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
              '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"s3d","arguments":{"op":"figure_poses","params":{}}}}' \
  | structural3d mcp --root /tmp/s3d --mode single
```

### B. A command line, from any language or shell-tool harness

```
$ structural3d call figure_view '{"pose": "wave", "yaw": 150}' --root /path/to/workdir
$ echo '{"pose": "wave"}' | structural3d call figure_view - --root /path/to/workdir
$ structural3d call figure_view @params.json --root /path/to/workdir
```

Each call prints one JSON object on standard output and nothing else. The exit status is 0 when
`ok` is true, 1 when it is false and 2 for a usage error. A harness that only has a shell tool can
give the model the single line "run `structural3d call help` first", and the model can find the
rest from there. That is how outside agents were tested (see Frontier).

### C. A function-calling loop (Python)

```python
import json
from structural3d import tool

definitions = tool.describe()                 # or tool.describe(mode="single")
# hand `definitions` to the model as its tools: each is {"name", "description", "input_schema"}

def on_tool_call(name, arguments):
    answer = tool.dispatch(name, arguments, root=WORKDIR)
    return json.dumps(answer)                 # ok or not, give the WHOLE answer back to the model
```

`structural3d describe --format openai` prints the definitions in the
`{"type": "function", "function": {...}}` shape. `--format mcp` prints them in MCP's shape.

### D. A host whose tools are processes or actors (Erlang/Elixir, Go, ...)

Wrap the command line. At start-up, register `structural3d describe --mode single` as the
catalogue entry, and refuse to register if `structural3d call versions` fails. Give each job its
own working directory as `--root`. Map `ok: false` to your own failure classes by `error.kind`:
`bad_params` and `refused` are the caller's to correct, `unavailable` and `internal` are the
host's. Keep `cautions` and `assumed` in what the model sees. `docs/integrations.md` has the
details.

### One tool or fourteen

`describe()` gives one tool per operation, about 15,900 characters of definitions, and the model
pays for them on every step. `describe(mode="single")` gives one tool of about 2,200 characters,
and the model calls `help` for an operation's parameters when it needs them. Use the single form
when the harness has many tools or a small context. Use one tool per operation when the model is
weak at two-step use.

## The operations

| Operation | What it answers |
|---|---|
| `help` | what the tool does; the parameters of one operation; `scene_json` (how to write a scene as JSON, with a complete example), `conventions`, `limits` |
| `versions` | the versions in use and which optional packages are present |
| `scene_check` | is this scene record valid; every problem, in words |
| `scene_project` | a scene through one of its cameras: a box per thing, joints per figure, far to near |
| `figure_poses` | the named poses; one pose as a figure to put into a scene |
| `figure_view` | a posed figure seen from a chosen side, landing in a box of a page: box, joints, a sentence |
| `turnaround` | one figure from several sides: what each view shows and hides |
| `camera_from_vanishing_points` | a camera from where the vanishing points are: perspective by design, or fitted to measured points |
| `camera_from_lines` | the camera of a picture from its straight line segments |
| `picture_to_scene` | joints (and depth) read from a picture, turned into a scene: camera, ground, posed figures |
| `picture_surfaces` | floors, walls, table tops and the objects standing off them, from a point map |
| `figure_mesh` | a figure of a scene as GLB, STL or OBJ, optionally textured from the picture |
| `adherence` | does a picture's detected pose match the planned one: a score in head heights |
| `measure_data` | a table of numbers as points: variance by direction against a shuffled control, hull volume |

`docs/tool-reference.md` lists every parameter. It is generated from the code.

Underneath, the same functions are a Python library you can use directly:

```python
from structural3d import scene_record as sr, scene_project as sp, figure_poses as fp

scene = sr.scene(dim=3, id="yard", nodes=[
    sr.node("floor", shape=sr.plane([6, 6], axes=[0, 2]), kind="mask"),
    sr.node("crate", shape=sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.8, 0, -1.0], rotate=sr.euler(yaw=30)),
    sr.node("ann", shape=fp.figure("stand"), translate=[-0.8, 0, 0.3], caption="A woman in a yellow raincoat."),
], cameras=[sr.camera("main", eye=[4, 1.6, 6], target=[0, 0.8, 0], fov=50, w=832, h=1216)])
record, info = sp.project(scene, "main")
print(sp.table(record))
```

A scene is a plain JSON record (`"schema": "crane-scene/1"`), and a projected page is
`"crane-element/1"`. The names come from the system the library was first written for. They are
kept so that records stay interchangeable with it.

## Every answer has the same shape

```
{"ok": true,  "op", "version", "summary", "result", "files", "cautions", "assumed"}
{"ok": false, "op", "version", "error": {"kind", "message", "hint"}}
```

- `summary` is a few lines written for a model to read. `result` holds the same content as data.
- Large things (scenes, drawings, meshes, arrays) are written under the working root and listed in
  `files`. They are never returned inline, so an answer stays between a few hundred and a few
  thousand characters.
- `cautions` and `assumed` are the library's own statements about what it could not measure and
  what it took for granted. A camera with `reliable: false` is a guess. Pass these on.
- An error's kind is one a harness can route on: `unknown_op`, `bad_params` (the hint gives the
  right spelling of a misspelt parameter), `bad_input`, `refused` (the library declined and says
  why), `unavailable` (an optional package is absent) or `internal`.
- File paths are relative to the working root (`--root`, else `STRUCTURAL3D_ROOT`, else the
  current directory). A path that leaves the root, by `..`, by being absolute or through a
  symlink, is refused.

## You bring the perception

Turning a picture into a scene needs things read from that picture. The library reads the output
of those readers. It runs none of them.

| What | Form | Where it can come from |
|---|---|---|
| joints of each person | `{"nose": [x, y], ...}` with the eighteen OpenPose body names, or a detector's OpenPose-format JSON | any 2D pose detector |
| point map (optional) | `(H, W, 3)` metres in the camera's frame, `.npy` or `.npz` | a metric geometry model such as MoGe-2 |
| relative depth (optional) | `(H, W)`, larger is nearer | any monocular depth model |
| line segments (optional) | `[[x0, y0, x1, y1], ...]` | any line detector |

Each of those models has its own licence, and choosing one is up to you. `optional-components.json`
lists candidates, their licences, and what the library does without each. `docs/perception.md`
gives the conventions in full.

## Frontier: what is being worked on, and what is unresolved

Read `docs/limits.md` before building on this. It gives the measured numbers behind each line
below.

**Known limits a first user will meet**

- The figure is a jointed mannequin of eighteen joints with average proportions unless a fit
  measures them. It has no clothes, hair, fingers or face, and loose clothing reads as body.
- One picture gives one viewpoint. What the camera did not see is not recovered: a figure's back
  is coloured from its front (mirrored on a texture, carried round on a single surface's vertex
  colours), and an object's far side is closed flat.
- With joints alone, every limb could tilt toward the viewer or away, and the answer lists which.
  A metric point map settles most of them: 69 to 74 of 100 synthetic scenes come out with every
  limb right on the first reading, against 3 of 100 with joints alone.
- A camera from straight lines is unreliable on pictures of people, and says so.
- In a picture of several people, each is fitted alone, and who hides whom is not reasoned about.
  Crowds are triaged into a few main figures and a cheaper crowd fit.
- Surfaces are planes and boxes with no categories.
- Metric scale on generated pictures is loose (fitted heights from 1.3 to 2.6 m).

**Active lines of work**

- **A rigged, single-surface character asset.** `figure_mesh` with `surface: "rigged"` welds the
  figure into one closed surface in numpy, skins it smoothly and binds it in an A-pose; a picture
  colours it per vertex (glTF `COLOR_0`). Before it is a game asset it still needs: a texture atlas
  and a normal map (today an outside remesher's job, which plugs into `scene_bake`'s seam, not into
  the tool), a seen back rather than a filled one, the lighting taken out of the colour, levels of
  detail, and clothes and hair as geometry.
- **The unseen side.** An image-editing model that draws a figure from another side is the
  candidate for colouring the back. It has not been tested yet.
- **Default proportions.** Fits to real pictures want a torso about 5 % longer than the standard
  table. The spread between pictures is larger than the effect, so the default is unchanged.

**Measured with agents.** Four small open-weight models were given nothing but the tool's own
`help`, five tasks, three draws per door (fourteen-tool MCP, single-tool MCP, single-tool in a host's real conversation shape, and the
command line). Three of them passed every draw under the strict rule (every task right, no error
left unrecovered, every hinted error fixed at the very next call): 12 of 12 each. The fourth got
every task right in 11 of 12 draws and passed the strict rule in 5 of 12, because after a hinted
error it usually read `help` once before fixing the call. No answer was fabricated. Before that,
two rounds of frontier-lab agents used it from its `help` alone, all tasks done.
`docs/integrations.md` has the per-model table. This release was accepted on that measurement as
it stands.

**Unresolved before a 1.0**

- The stateless MCP revision is checked against the specification's shapes, not against a real
  client of that revision.
- Import into a game engine or 3D editor has not been tested. GLB files were checked in a web glTF
  viewer and by reading them back.
- The library's comments keep every measured number and say what was measured; the dates and
  internal references of those measurements are kept in the tree the library was developed in.
- Three function names are used by more than one module (`vanishing_points`, `surface_map`,
  `perspective_kind`).
- The answer shape of `structural3d.tool` is not yet frozen. Until 1.0, a change to it or to the
  scene record's schema bumps the minor version (`CHANGELOG.md`); from 1.0 the answer shape follows
  semantic versioning strictly.

## Citing

Attribution is the one thing this project asks for. If you use structural3d in published work,
please cite it (`CITATION.cff`). Where you rely on one of the methods it implements, please also
cite that method's source, listed in `docs/references.md`: vanishing-point calibration, lens
models, multi-viewpoint composition, the anthropometric tables behind the average figure, and the
models whose output it reads. The MIT licence also requires the copyright notice to stay with
copies of the code.

## Development

See `DEVELOPMENT.md`. It covers where the code is developed today, how to tell whether this tree
is current, and the tests and gates a change must pass.

AI coding agents: `AGENTS.md` gives the same rules in short, and how to keep the citations.
