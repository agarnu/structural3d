"""structural3d.tool: one door for agents and harnesses.

(Imported as a flat module, beside the library's modules rather than inside the package, it finds
them on the import path and calls itself version FLAT_VERSION; everything else is the same.)

Every operation takes a JSON object and returns a JSON object. Nothing here keeps state between
calls, loads a model, opens a network connection or starts a process. The scene record is the
state, and the caller holds it (inline, or as a file under the working root).

    from structural3d import tool
    tool.call("figure_view", {"pose": "wave", "slot": [116, 96, 716, 1160], "frame": [832, 1216], "yaw": 150})
    tool.describe()            # the operations as tool definitions (name, description, input_schema)

THE ANSWER, always this shape:

    {"ok": true,  "op": "...", "version": "...", "summary": "a few lines to read",
     "result": {...}, "files": [{"path", "kind", "bytes"}], "cautions": [...], "assumed": [...]}
    {"ok": false, "op": "...", "version": "...", "error": {"kind", "message", "hint"}}

`cautions` and `assumed` are the library's own statements about what it could not measure and what
it took for granted. They are part of the answer, not decoration: a camera with `reliable: false`
is a guess.

ERROR KINDS
    unknown_op    no such operation (the hint lists the nearest names)
    bad_params    a parameter is missing, misspelt or of the wrong type
    bad_input     a file could not be read, or the data has the wrong form
    refused       the library declined, and says why (too few lines for a camera, a point map with y up, ...)
    unavailable   an optional package is absent (Pillow for drawings)
    internal      a defect here; the message carries the exception

FILES
    Every path is relative to the working root (the `root` argument, else the environment variable
    STRUCTURAL3D_ROOT, else the current directory). A path that leaves the root is refused.
    Large things are never returned inline: scenes, drawings, meshes and arrays are written under
    the root and their paths come back in `files`.

CONVENTIONS
    pictures      pixels, x to the right, y DOWN, origin at the top left; size is [width, height]
    world         metres, y UP by default (a scene may say otherwise); a figure's own left and right
    keypoints     {"nose": [x, y], ...} with the OpenPose BODY-18 names: nose neck r_shoulder r_elbow
                  r_wrist l_shoulder l_elbow l_wrist r_hip r_knee r_ankle l_hip l_knee l_ankle r_eye
                  l_eye r_ear l_ear; a missing joint is left out
    point map     (H, W, 3) floats, metres, in the camera's frame (x right, y down, z forward), as
                  MoGe and similar models give it; a .npy file, or .npz with the array `points`
    yaw, pitch    where the VIEWER stands: yaw 0 in front of the figure, 90 at its own left side,
                  180 behind, 270 at its own right side. Three-quarter views are the diagonals:
                  45 and 315 three-quarter FRONT, 135 and 225 three-quarter BEHIND (135: behind its
                  left shoulder). 160-200 is "from behind", not three-quarter. Pitch: above level
    hidden        a figure's `hidden` joints are the ones its own body covers from this viewpoint. Eyes
                  and ears on the far side of the head are left out of `keypoints`, as a detector
                  would not find them. The nose and the limb joints stay in `keypoints` even when
                  hidden, because a layout needs the whole skeleton: read `hidden` to know which.
    pose_text     a caution that says "pose_text is false" means: a limb points toward or away from the
                  viewer, so do NOT describe this pose from the flat joints; use the answer's
                  `pose_words` sentence, which is computed in 3D.
    ok            `ok` says the operation ran. A verdict is in the result (scene_check: `valid`;
                  a camera: `reliable`).
"""
import difflib
import importlib
import inspect
import json
import os

__all__ = ["call", "describe", "ops", "ToolError", "OPS"]

MAX_INLINE_ARRAY = 64          # an array longer than this is never put into an answer
MAX_SUMMARY = 6000             # characters


class ToolError(Exception):
    def __init__(self, kind, message, hint=None):
        Exception.__init__(self, message)
        self.kind, self.message, self.hint = kind, message, hint


#: the door's version when it runs as a flat module beside the library (no package, so no __version__)
FLAT_VERSION = "0.1.0"


def _version():
    if __package__:
        return importlib.import_module(__package__).__version__
    return FLAT_VERSION


def _mod(name):
    """A library module, from the package when this is one, else from the same directory (flat layout)."""
    if __package__:
        return importlib.import_module("." + name, __package__)
    return importlib.import_module(name)


# ---------------------------------------------------------------------------------------------------
# the working root and what crosses it
# ---------------------------------------------------------------------------------------------------

def _root(root):
    return os.path.realpath(root or os.environ.get("STRUCTURAL3D_ROOT") or os.getcwd())


def _inside(root, path, what):
    if not isinstance(path, str) or not path:
        raise ToolError("bad_params", "%s must be a file path (a string)" % what)
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
    if full != root and not full.startswith(root + os.sep):
        raise ToolError("refused", "%s leaves the working root: %s" % (what, path),
                        "give a path relative to the root (%s)" % root)
    return full


def _read_json(root, value, what):
    """An inline JSON value, or the path of a JSON file under the root."""
    if isinstance(value, str):
        full = _inside(root, value, what)
        try:
            with open(full, encoding="utf-8") as fh:
                return json.load(fh)
        except OSError as e:
            raise ToolError("bad_input", "%s: cannot read %s (%s)" % (what, value, e.strerror or e))
        except ValueError as e:
            raise ToolError("bad_input", "%s: %s is not JSON (%s)" % (what, value, e))
    return value


def _read_array(root, value, what, key="points"):
    """A numpy array from a .npy or .npz file under the root, or from nested lists."""
    import numpy as np
    if isinstance(value, str):
        full = _inside(root, value, what)
        try:
            got = np.load(full, allow_pickle=False)
        except OSError as e:
            raise ToolError("bad_input", "%s: cannot read %s (%s)" % (what, value, e.strerror or e))
        except ValueError as e:
            raise ToolError("bad_input", "%s: %s is not a .npy or .npz array file (%s)" % (what, value, e))
        if hasattr(got, "files"):
            name = key if key in got.files else (got.files[0] if len(got.files) == 1 else None)
            if name is None:
                raise ToolError("bad_input", "%s: %s holds %s; name the array `%s`" % (what, value, list(got.files), key))
            got = got[name]
        return np.asarray(got, dtype=float)
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise ToolError("bad_input", "%s is not an array of numbers (%s)" % (what, e))


def _out(root, path, default):
    full = _inside(root, path or default, "the output path")
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def _file(root, full, kind):
    return {"path": os.path.relpath(full, root), "kind": kind, "bytes": os.path.getsize(full)}


def _write_json(root, full, value, kind):
    with open(full, "w", encoding="utf-8") as fh:
        json.dump(_plain(value, limit=None), fh)
    return _file(root, full, kind)


def _plain(o, limit=MAX_INLINE_ARRAY):
    """`o` as plain JSON values. numpy scalars and small arrays become numbers and lists; an array
    longer than `limit` becomes {"array": [shape]} (limit None: every array is written out)."""
    try:
        import numpy as np
    except ImportError:          # the parts that work without numpy return no arrays
        np = None
    if isinstance(o, dict):
        return {str(k): _plain(v, limit) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v, limit) for v in o]
    if np is not None:
        if isinstance(o, np.ndarray):
            if limit is not None and o.size > limit:
                return {"array": list(o.shape)}
            return _plain(o.tolist(), limit)
        if isinstance(o, np.generic):
            return o.item()
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def _r(v, n=1):
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    return round(float(v), n) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def _element(e, keypoints=True):
    """One projected element, shortened to what a layout needs."""
    out = {"id": e.get("id"), "kind": e.get("kind"), "bbox": _r(e.get("bbox"))}
    for k in ("entity", "caption", "parent"):
        if e.get(k):
            out[k] = e[k]
    if e.get("depth") is not None:
        out["depth"] = _r(e["depth"], 3)
    if e.get("figure"):
        out["figure"] = e["figure"]
    if e.get("head_size") is not None:
        out["head_size"] = _r(e["head_size"])
    if keypoints and e.get("keypoints"):
        out["keypoints"] = {k: _r(v) for k, v in e["keypoints"].items()}
    return out


def _notes(*things):
    """(cautions, assumed) gathered from the library's own answers, in order, without repeats."""
    cautions, assumed = [], []
    for t in things:
        if not isinstance(t, dict):
            continue
        for key, into in (("cautions", cautions), ("warnings", cautions), ("assumed", assumed)):
            for s in t.get(key) or []:
                if isinstance(s, str) and s not in into:
                    into.append(s)
    return cautions, assumed


# ---------------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------------

_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": (list, tuple), "object": dict}


_RECORD_KEYS = ("schema", "nodes", "cameras", "dim")


#: names small models give a parameter that this tool calls otherwise (measured with small open-weight models: one sent
#: figure_mesh {"type": "glb"} in 6 of 6 single-tool draws and camera_from_vanishing_points {"image": {"w", "h"}},
#: whose nearest spelling, "target", was the wrong steer). Used for the hint only: the call is still refused.
_SYNONYMS = {
    "formats": ("type", "format", "file_type", "filetype", "output_format", "export_format", "extension", "kind"),
    "size": ("image", "image_size", "frame_size", "resolution", "dimensions", "picture_size", "wh"),
    "name": ("save_mesh", "save", "output", "output_path", "out", "file", "filename", "file_name", "path", "save_as"),
    "pose": ("pose_name", "poses", "action"),
    "vanishing": ("vanishing_points", "vps", "vp"),
    "scene": ("scene_path", "scene_file", "record"),
}


def _synonym_hint(op, k, v, props):
    """A hint naming the parameter `k` was meant as, with its value rewritten when the shape differs; None if none."""
    for target, names in _SYNONYMS.items():
        if k.lower() not in names or target not in props:
            continue
        if target == "formats":
            fmts = v if isinstance(v, list) else [v]
            return 'use "formats": %s (a list: any of glb, stl, obj)' % json.dumps([str(f).lower().lstrip(".") for f in fmts])
        if target == "size":
            if isinstance(v, dict) and {"w", "h"} <= set(v):
                return 'use "size": [%s, %s] (the picture\'s [width, height] in pixels)' % (v["w"], v["h"])
            return 'use "size": [width, height] in pixels'
        if target == "name" and "out_dir" in props:
            return ('this operation writes its own files: "name" is the file stem, "out_dir" the folder (default out), '
                    '"formats" the kinds; the answer gives each path')
        return 'use "%s": %s' % (target, props[target].get("description", ""))
    return None


def _check_params(op, params):
    props = op["schema"]["properties"]
    if "scene" in props and "scene" not in params and any(k in params for k in _RECORD_KEYS) \
            and not any(k in props for k in params if k in _RECORD_KEYS):
        raise ToolError("bad_params", "%s got a bare scene record as its parameters" % op["name"],
                        'wrap it: {"scene": <the record>} (the record goes under "scene", or give the path of its JSON file)')
    for k in params:
        if k not in props:
            syn = _synonym_hint(op, k, params[k], props)
            near = [] if syn else difflib.get_close_matches(k, list(props), n=3, cutoff=0.5)
            raise ToolError("bad_params", "%s has no parameter %r" % (op["name"], k),
                            (syn + "; " if syn else "") + ("did you mean %s? " % " or ".join(near) if near else "")
                            + "its parameters: " + ", ".join(props))
    for k in op["schema"].get("required", []):
        if params.get(k) is None:
            raise ToolError("bad_params", "%s needs %r: %s" % (op["name"], k, props[k].get("description", "")),
                            ("the call arrived with no parameters at all; " if not params else "")
                            + "its parameters: " + ", ".join(props))
    for k, v in params.items():
        if v is None:
            continue
        want = props[k].get("type")
        wants = want if isinstance(want, list) else [want] if want else []
        if wants and not any(isinstance(v, _TYPES[w]) and not (w in ("number", "integer") and isinstance(v, bool)) for w in wants):
            raise ToolError("bad_params", "%s: %r must be %s, got %s" % (op["name"], k, " or ".join(wants), type(v).__name__),
                            props[k].get("description"))
        if "enum" in props[k] and v not in props[k]["enum"]:
            raise ToolError("bad_params", "%s: %r must be one of %s" % (op["name"], k, ", ".join(map(str, props[k]["enum"]))))


def _pair(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ToolError("bad_params", "%s must be [width, height]" % what)
    return (int(v[0]), int(v[1]))


def _scene(root, params):
    sc = _read_json(root, params.get("scene"), "scene")
    if not isinstance(sc, dict):
        raise ToolError("bad_params", "scene must be a scene record (an object) or the path of one")
    return sc


def json_error(text, err):
    """Where a JSON text (a command line's PARAMS) stops being JSON, in words a caller can act on: the position, the
    text there, and the innermost bracket still open, or the one a closer does not match. `err` is the
    json.JSONDecodeError; anything else is returned as its own text."""
    pos = getattr(err, "pos", None)
    if not isinstance(text, str) or not isinstance(pos, int):
        return str(err)
    if not text.strip():
        return "there is no JSON text at all (an empty PARAMS: forgot the argument, or `-` with nothing on stdin?)"
    out = "%s at character %d, here: ...%s..." % (getattr(err, "msg", "invalid JSON"), pos, text[max(0, pos - 40):pos + 25])
    stack, in_str, esc = [], False, False
    for i, ch in enumerate(text[:pos]):
        if in_str:
            esc = (not esc) and ch == "\\"
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str, esc = True, False
        elif ch in "{[":
            stack.append((ch, i))
        elif ch in "}]" and stack:
            stack.pop()
    here = text[pos] if pos < len(text) else ""
    if stack:
        ch, i = stack[-1]
        want = "]" if ch == "[" else "}"
        if here in "}]" and here and here != want:
            out += "; the %s opened at character %d (...%s...) is closed here with %s: it needs %s" % (ch, i, text[i:i + 30], here, want)
        elif ch == "[" and here == ":":
            out += ("; the [ opened at character %d (...%s...) is still open: a list holds values, not \"key\": value, "
                    "so close it with ] first" % (i, text[i:i + 30]))
        else:
            out += "; the innermost bracket still open is the %s at character %d (...%s...)" % (ch, i, text[i:i + 30])
    return out


def _nearest(name, names, what):
    """A hint that never reads as the whole list when it is not: the nearest names first, then all."""
    names = list(names)
    near = difflib.get_close_matches(str(name), names, n=3, cutoff=0.4)
    return ("nearest: %s; " % ", ".join(near) if near else "") + "all %s: %s" % (what, ", ".join(names))


def _show(v, n=2):
    """A number for a summary line; a value that was not measured says so."""
    return "not measured" if v is None else str(_r(v, n))


def _figure_scene(root, params):
    """(scene, node id) from either a scene and a node, or a named pose."""
    sr, fp = _mod("scene_record"), _mod("figure_poses")
    if params.get("scene") is not None:
        sc = _scene(root, params)
        node = params.get("node")
        ids = [n.get("id") for n in sc.get("nodes", [])]
        if node is None:
            figures = [n.get("id") for n in sc.get("nodes", []) if (n.get("shape") or {}).get("type") == "skeleton"]
            if len(figures) != 1:
                raise ToolError("bad_params", "say which node: this scene has %d figures" % len(figures), "nodes: " + ", ".join(map(str, ids)))
            node = figures[0]
        if node not in ids:
            raise ToolError("bad_params", "the scene has no node %r" % node, "nodes: " + ", ".join(map(str, ids)))
        return sc, node
    pose = params.get("pose") or "stand"
    if isinstance(pose, str) and pose not in fp.names():
        raise ToolError("bad_params", "no pose named %r" % pose, _nearest(pose, fp.names(), "poses"))
    extra = {}
    if params.get("caption"):
        extra["caption"] = params["caption"]
    if params.get("parts"):
        extra["parts"] = params["parts"]
    shape = fp.figure(pose, stature=float(params.get("stature") or 1.75), **(params.get("overrides") or {}))
    return sr.scene(dim=3, id="figure", nodes=[sr.node("figure", shape=shape, **extra)]), "figure"


# ---------------------------------------------------------------------------------------------------
# the operations
# ---------------------------------------------------------------------------------------------------

def _op_versions(root, p):
    out = {"structural3d": _version()}
    try:
        out.update(_mod("scene_nd").versions())
    except ImportError as e:
        out["numpy"] = None
        out["note"] = "numpy is absent (%s): only scene_check, figure_poses and help work" % e
    try:
        import PIL
        out["pillow"] = PIL.__version__
    except ImportError:
        out["pillow"] = None
    return {"result": out, "summary": ", ".join("%s %s" % kv for kv in out.items())}


_TOPICS = {
    "scene": ("scene_record", "how to write a scene record: nodes, shapes, transforms, cameras, views"),
    "projection": ("scene_project", "scene -> picture: what an element holds, the table, drawings"),
    "poses": ("figure_poses", "the named poses, how to change one, the figure's joints"),
    "layout": ("scene_layout", "a figure into a slot of a page, viewpoints, pose words, adherence"),
    "lift": ("scene_lift", "2D joints -> a posed figure when there is no depth; why depth is ambiguous"),
    "lines": ("scene_lines", "a camera from the straight lines of a picture"),
    "fit": ("scene_fit", "2D joints + depth -> a posed figure with measured depth"),
    "camera": ("scene_camera", "camera and ground from a point map"),
    "picture": ("scene_picture", "one picture -> one scene"),
    "people": ("scene_people", "several people: main, crowd, rejected"),
    "surfaces": ("scene_surfaces", "planes and objects from a point map"),
    "solids": ("scene_solid", "a figure as solids; ray casting; synthetic point maps"),
    "mesh": ("scene_mesh", "meshes, texture baking, GLB / STL / OBJ"),
    "bake": ("scene_bake", "per-vertex colour from a picture (glTF COLOR_0), and the seam other bakers plug into"),
    "kernel": ("scene_nd", "cameras, lenses, composite views, vanishing points, measures, in any dimension"),
}


def _op_help(root, p):
    topic = p.get("topic") or "overview"
    if topic == "overview":
        lines = ["structural3d %s: structure, not appearance. Operations:" % _version()]
        lines += ["  %-18s %s" % (o["name"], o["summary"]) for o in OPS.values()]
        lines += ["", "For the PARAMETERS of an operation: help {\"topic\": \"<operation name>\"}.",
                  "Other topics: scene_json (how to write a scene as JSON, with a complete example), conventions "
                  "(pixels, metres, joint names, yaw, files), limits (what this does not do).",
                  "", "References of the Python library behind the operations (they describe Python calls such as sr.camera(...), "
                  "NOT operation parameters; read them when you import structural3d yourself):"]
        lines += ["  %-12s %s" % (k, v[1]) for k, v in _TOPICS.items()]
        return {"result": {"ops": list(OPS), "topics": ["scene_json", "conventions", "limits"] + list(_TOPICS)}, "summary": "\n".join(lines), "uncut": True}
    if topic == "scene_json":
        return {"result": {"topic": topic, "example": SCENE_JSON_EXAMPLE}, "summary": SCENE_JSON, "uncut": True}
    if topic == "conventions":
        doc = inspect.getdoc(inspect.getmodule(_op_help))
        return {"result": {"topic": topic}, "summary": doc[doc.index("THE ANSWER"):], "uncut": True}
    if topic == "limits":
        return {"result": {"topic": topic}, "summary": LIMITS, "uncut": True}
    if topic in OPS:
        o = OPS[topic]
        text = "%s: %s\n\n%s\n\nparameters:\n%s" % (o["name"], o["summary"], o["doc"], json.dumps(o["schema"]["properties"], indent=1))
        return {"result": {"topic": topic, "input_schema": o["schema"]}, "summary": text, "uncut": True}
    if topic in _TOPICS:
        return {"result": {"topic": topic, "module": _TOPICS[topic][0]}, "summary": inspect.getdoc(_mod(_TOPICS[topic][0])), "uncut": True}
    raise ToolError("bad_params", "no help topic %r" % topic,
                    _nearest(topic, ["overview", "conventions", "limits", "scene_json"] + list(OPS) + list(_TOPICS), "topics"))


def _op_scene_check(root, p):
    sr = _mod("scene_record")
    sc = _scene(root, p)
    problems = [str(x) for x in sr.validate(sc)]
    res = {"valid": not problems, "problems": problems, "dim": sc.get("dim"),
           "nodes": [n.get("id") for n in sc.get("nodes", []) if isinstance(n, dict)],
           "cameras": [c.get("id") for c in sc.get("cameras", []) if isinstance(c, dict)]}
    if not problems:
        res["views"] = list(sr.view_ids(sc))
    summary = "valid: %d node(s), view(s) %s" % (len(res["nodes"]), ", ".join(res.get("views", []))) if not problems \
        else "NOT VALID, %d problem(s):\n" % len(problems) + "\n".join("  " + x for x in problems)
    return {"result": res, "summary": summary}


def _valid_scene(root, p):
    sr = _mod("scene_record")
    sc = _scene(root, p)
    problems = sr.validate(sc)
    if problems:
        raise ToolError("bad_input", "the scene is not valid: " + "; ".join(str(x) for x in problems[:4]),
                        "scene_check lists every problem; help {\"topic\": \"scene\"} is the reference")
    return sc


def _view(sc, p):
    sr = _mod("scene_record")
    views = list(sr.view_ids(sc))
    view = p.get("view") or (views[0] if views else None)
    if view not in views:
        raise ToolError("bad_params", "the scene has no view %r" % view, "views: " + ", ".join(views) if views else "the scene has no camera")
    return view


def _op_scene_project(root, p):
    sp = _mod("scene_project")
    sc = _valid_scene(root, p)
    view = _view(sc, p)
    size = _pair(p["size"], "size") if p.get("size") else None
    rec, info = sp.project(sc, view, size=size)
    files = []
    if p.get("save_record"):
        files.append(_write_json(root, _out(root, p["save_record"], None), rec, "page-record"))
    if p.get("svg"):
        full = _out(root, p["svg"], None)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(sp.to_svg(sc, view, size=size, labels=True))
        files.append(_file(root, full, "svg"))
    if p.get("png"):
        full = _out(root, p["png"], None)
        try:
            sp.to_png(sc, view, path=full, size=size, labels=True)
        except ImportError:
            raise ToolError("unavailable", "a PNG drawing needs Pillow", "ask for `svg` instead, or install structural3d[draw]")
        files.append(_file(root, full, "png"))
    res = {"view": view, "kind": info.get("kind"), "frame": info.get("frame"), "order": info.get("order"),
           "clipped": info.get("clipped"), "outside": info.get("outside"), "unseen": info.get("unseen"),
           "elements": [_element(e, keypoints=bool(p.get("keypoints", True))) for e in rec["elements"]]}
    cautions, assumed = _notes(info)
    return {"result": res, "summary": sp.table(rec), "files": files, "cautions": cautions, "assumed": assumed}


def _op_figure_poses(root, p):
    fp = _mod("figure_poses")
    if p.get("pose") is None:
        table = {n: fp.describe(n) for n in fp.names()}
        return {"result": {"poses": table}, "summary": "\n".join("%-14s %s" % kv for kv in table.items())}
    pose = p["pose"]
    if pose not in fp.names():
        raise ToolError("bad_params", "no pose named %r" % pose, _nearest(pose, fp.names(), "poses"))
    over = p.get("overrides") or {}
    shape = fp.figure(pose, stature=float(p.get("stature") or 1.75), **over)
    warn = [str(w) for w in fp.warnings(fp.pose(pose, **over))]
    return {"result": {"pose": pose, "describe": fp.describe(fp.pose(pose, **over)), "shape": shape}, "cautions": warn,
            "summary": "%s: %s\nput result.shape into a scene node as its `shape`" % (pose, fp.describe(fp.pose(pose, **over)))}


def _op_figure_view(root, p):
    sp, sl = _mod("scene_project"), _mod("scene_layout")
    sc, node = _figure_scene(root, p)
    frame = _pair(p.get("frame") or [832, 1216], "frame")
    slot = p.get("slot") or [round(frame[0] * 0.05), round(frame[1] * 0.05), round(frame[0] * 0.95), round(frame[1] * 0.95)]
    kw = {k: p[k] for k in ("distance", "fov", "lens", "align", "fill") if p.get(k) is not None}
    got = sl.figure_into_slot(sc, node, [float(v) for v in slot], frame, yaw=float(p.get("yaw") or 0.0),
                              pitch=float(p.get("pitch") or 0.0), **kw)
    words = sl.pose_words(got["scene"], node, got["camera"]["id"])
    files = []
    if p.get("save_scene"):
        files.append(_write_json(root, _out(root, p["save_scene"], None), got["scene"], "scene"))
    if p.get("save_record"):
        files.append(_write_json(root, _out(root, p["save_record"], None), {"elements": got["elements"]}, "page-record"))
    if p.get("png"):
        full = _out(root, p["png"], None)
        try:
            sl.overlay({"elements": got["elements"]}, full)
        except ImportError:
            raise ToolError("unavailable", "a PNG drawing needs Pillow", "install structural3d[draw]")
        files.append(_file(root, full, "png"))
    res = {"node": node, "camera": got["camera"]["id"], "slot": _r(slot), "frame": list(frame), "pose_words": words,
           "elements": [_element(e) for e in got["elements"]], "fit": _plain(got.get("fit"))}
    cautions, assumed = _notes(got.get("info"), got.get("fit"))
    return {"result": res, "summary": sp.table({"elements": got["elements"]}) + "\n" + words, "files": files,
            "cautions": cautions, "assumed": assumed}


def _op_turnaround(root, p):
    sp, sl = _mod("scene_project"), _mod("scene_layout")
    sc, node = _figure_scene(root, p)
    size = _pair(p.get("size") or [832, 1216], "size")
    yaws = [float(y) for y in (p.get("yaws") or [0, 45, 90, 135, 180, 225, 270, 315])]
    views = sl.sweep(sc, node, yaws, pitch=float(p.get("pitch") if p.get("pitch") is not None else 10.0), size=size)
    rows, lines, tiles = [], [], []
    for v in views:
        fig = next((e for e in v["elements"] if e.get("figure")), None)
        row = {"yaw": v["yaw"], "camera": v["camera"]["id"], "elements": [_element(e, keypoints=bool(p.get("keypoints"))) for e in v["elements"]]}
        if fig:
            row["figure"] = fig["figure"]
            lines.append("yaw %5.0f  facing: %s; left_is: %s; head_shows: %s; hidden: %s" % (
                v["yaw"], fig["figure"].get("facing"), fig["figure"].get("left_is"), fig["figure"].get("head_shows"),
                ", ".join(fig["figure"].get("hidden") or []) or "-"))
        else:
            lines.append("yaw %5.0f\n%s" % (v["yaw"], sp.table({"elements": v["elements"]})))
        rows.append(row)
        tiles.append(v["elements"])
    files = []
    if p.get("png"):
        full = _out(root, p["png"], None)
        try:
            sl.sheet([sl.overlay({"elements": t}, scale=0.4) for t in tiles], full, cols=min(4, len(tiles)),
                     labels=["yaw %g" % y for y in yaws])
        except ImportError:
            raise ToolError("unavailable", "a contact sheet needs Pillow", "install structural3d[draw]")
        files.append(_file(root, full, "png"))
    return {"result": {"node": node, "views": rows}, "summary": "\n".join(lines), "files": files}


def _op_camera_from_lines(root, p):
    lines = _mod("scene_lines")
    segs = _read_json(root, p.get("segments"), "segments")
    cam = lines.camera_from_segments(segs, _pair(p["size"], "size"), fov_hint=p.get("fov_hint"), seed=int(p.get("seed") or 0))
    res = {k: cam.get(k) for k in ("camera", "kind", "f", "fov", "pitch_deg", "roll_deg", "heading_deg", "vanishing",
                                   "residual_deg", "supporting", "f_spread", "f_measured", "reliable")}
    cautions, assumed = _notes(cam)
    summary = "%s perspective, fov %.1f, pitch %.1f, roll %.1f | reliable: %s%s" % (
        cam["kind"], cam["fov"], cam["pitch_deg"], cam["roll_deg"], cam["reliable"],
        "" if cam["reliable"] else " (read the cautions before using it)")
    return {"result": _plain(res), "summary": summary, "cautions": cautions, "assumed": assumed}


def _op_camera_from_vanishing_points(root, p):
    import numpy as np
    nd, sr = _mod("scene_nd"), _mod("scene_record")
    vps = p.get("vanishing")
    if not isinstance(vps, dict) or not vps:
        raise ToolError("bad_params", "vanishing must be an object: {\"+x\": [x, y], \"-z\": [x, y], \"y\": null}")
    size = _pair(p["size"], "size")
    kw = {"size": size, "id": p.get("id") or "vanishing"}
    for k in ("center", "eye", "target"):
        if p.get(k) is not None:
            kw[k] = [float(v) for v in p[k]]
    for k in ("f", "distance"):
        if p.get(k) is not None:
            kw[k] = float(p[k])
    if p.get("exact"):
        cam = nd.camera_from_vanishing_points(vps, **kw)
        got = {"camera": cam, "kind": nd.perspective_kind(cam), "exact": True, "f": cam.f, "center": cam.center,
               "moved": {}, "residual_deg": {}, "max_residual_deg": 0.0, "f_spread": 0.0, "center_moved": 0.0,
               "fitted": nd.vanishing_points(cam), "center_source": "the construction", "assumed": [], "cautions": []}
    else:
        got = nd.camera_fitted_to_vanishing_points(vps, **kw)
    cam = got["camera"]
    R = np.asarray(cam.R, dtype=float)
    sc = _valid_scene(root, p) if p.get("scene") is not None else None
    up_axis = {"x": 0, "y": 1, "z": 2}.get(str((sc or {}).get("up") or "y").lstrip("+-"), 1)
    if R[1][up_axis] > 0.5:        # the camera's DOWN axis is the world's up: the picture would be upside down
        raise ToolError("refused", "these vanishing points, as labelled, need a camera turned upside down (the world's up "
                        "would point down the picture), which no drawing means",
                        "swap the two points between their axes, or flip one axis' sign (\"-x\" for \"+x\"). In a right-handed "
                        "world with y up, a level camera looking between +x and -z sees +x converge on the RIGHT and -z on the LEFT")
    eye = np.asarray(cam.c, dtype=float)
    framed = None
    if sc is not None and all(p.get(k) is None for k in ("eye", "target", "distance")):
        # no eye given: frame the scene's things (not its masks: a floor or a wall would back the camera out of the room)
        sl = _mod("scene_layout")
        things = [n["id"] for n in sc.get("nodes", []) if n.get("shape") and n.get("kind") != "mask"] or None
        ext = sl.extent(sc, things)
        cx, cy = np.asarray(cam.center, dtype=float)
        room = 0.9 * min(cx, size[0] - cx, cy, size[1] - cy)
        half = float(np.arctan2(room, float(cam.f)))
        d = max(ext["radius"] / max(np.sin(half), 1e-6), 1.05 * ext["radius"])
        eye = np.asarray(ext["centre"], dtype=float) - R[2] * d
        framed = {"target": _r(ext["centre"], 3), "distance": _r(d, 3), "eye": _r(eye.tolist(), 3), "nodes": things or "all"}
    record = {"id": kw["id"], "pose": {"eye": eye.tolist(), "matrix": R.tolist()},
              "lens": "gnomonic", "f": float(cam.f), "image": {"w": size[0], "h": size[1]},
              "center": np.asarray(cam.center, dtype=float).tolist()}
    kind = got["kind"] if isinstance(got["kind"], str) else str(got["kind"])
    finite_moves = [v for v in got["moved"].values() if v != float("inf")]
    res = {"camera": record, "kind": kind, "exact": bool(got["exact"]), "f": _r(cam.f, 3),
           "fov_width_deg": _r(2 * float(np.degrees(np.arctan(size[0] / (2.0 * cam.f)))), 2), "center": _r(record["center"], 2),
           "center_source": got["center_source"], "center_moved": _r(got["center_moved"], 3),
           "fitted": {k: (None if v is None else _r(np.asarray(v).tolist(), 2)) for k, v in got["fitted"].items()},
           "moved": {k: (None if v == float("inf") else _r(v, 2)) for k, v in got["moved"].items()},
           "residual_deg": {k: _r(v, 3) for k, v in got["residual_deg"].items()},
           "max_residual_deg": _r(got["max_residual_deg"], 3), "f_spread": _r(got["f_spread"], 4)}
    if framed:
        res["framed"] = framed
    files = []
    if sc is not None:
        sc = dict(sc, cameras=[c for c in sc.get("cameras", []) if c.get("id") != record["id"]] + [record])
        problems = sr.validate(sc)
        if problems:
            raise ToolError("refused", "the scene does not take this camera: " + "; ".join(str(x) for x in problems[:3]))
        files.append(_write_json(root, _out(root, p.get("save_scene"), "out/scene_with_camera.json"), sc, "scene"))
    how = "the construction's own camera (the points agreed)" if got["exact"] else \
        "fitted: the points were moved by at most %s picture units, %s degrees per axis" % (
            _show(max(finite_moves) if finite_moves else 0.0), _show(got["max_residual_deg"], 3))
    where = got["center_source"]
    if got["center_moved"] > 1e-6:
        where += ", moved %s picture units onto the line through the two vanishing points" % _show(got["center_moved"])
    lines = ["%s perspective: f %s (%s degrees across the width), principal point %s from %s" % (
        kind, res["f"], res["fov_width_deg"], res["center"], where), how]
    if kind == "two-point":
        lines.append("in two-point perspective the two points and the principal point fix f (f squared = the principal point's distance "
                     "to one point times its distance to the other): move a point outward for a longer lens")
    if files:
        lines.append("camera %r added; scene written to %s (pass it as `scene`, the camera id as `view`)" % (record["id"], files[0]["path"]))
    else:
        lines.append("put result.camera into a scene's `cameras` list, or pass `scene` here to have it added")
    cautions, assumed = _notes(got)
    if framed:
        lines.append("eye placed to frame the scene's things (no eye, target or distance given): eye %s, %s m from their middle %s"
                     % (framed["eye"], framed["distance"], framed["target"]))
        assumed.append("the eye: placed to frame every node that is not a mask (give eye, or target and distance, to choose it)")
    elif all(p.get(k) is None for k in ("eye", "target", "distance")):
        assumed.append("the eye is at the world origin (give eye, or target and distance, to place it; with `scene` it is framed)")
    return {"result": res, "summary": "\n".join(lines), "files": files, "cautions": cautions, "assumed": assumed}


def _people(root, p):
    lift = _mod("scene_lift")
    size = _pair(p["size"], "size")
    if p.get("openpose") is not None:
        people = lift.read_openpose(_read_json(root, p["openpose"], "openpose"), size[0], size[1])
    else:
        people = _read_json(root, p.get("people"), "people")
    if isinstance(people, dict):
        people = [people]
    if not people:
        raise ToolError("bad_input", "no person was given", "people: [{\"keypoints\": {\"nose\": [x, y], ...}}], or openpose: a detector's JSON")
    people = [q if (isinstance(q, dict) and "keypoints" in q) else {"keypoints": q} for q in people]
    return size, people


def _figure_row(f):
    segs = f.get("segments") or {}
    return {"node": f["node"]["id"], "facing": f.get("facing"), "stature": _r(f.get("stature"), 3),
            "stature_source": f.get("stature_source"), "off_joints_heads": _r(f["residual"]["mean_off_heads"], 3),
            "worst_joint_heads": _r(f["residual"]["max_off_heads"], 3), "ambiguous": f.get("ambiguous"),
            "ambiguous_detail": {k: {"reads": "toward the viewer" if segs[k].get("toward") else "away from the viewer",
                                     "evidence": segs[k].get("evidence"), "other_reading_differs_deg": _r(segs[k].get("other_deg"), 1)}
                                 for k in (f.get("ambiguous") or []) if k in segs},
            "flipped": f.get("flipped") or [],
            "depth_kind": (f.get("depth") or {}).get("kind"), "missing": f.get("missing")}


def _op_picture_to_scene(root, p):
    size, people = _people(root, p)
    points = _read_array(root, p["points"], "points") if p.get("points") is not None else None
    kw = {}
    if p.get("nearness") is not None:
        kw["nearness"] = _read_array(root, p["nearness"], "nearness", key="nearness")
    if p.get("segments") is not None:
        kw["segments"] = _read_json(root, p["segments"], "segments")
    if p.get("fov") is not None:
        kw["fov"] = float(p["fov"])
    several = len(people) > 1
    flip = p.get("flip") or []
    if flip and several:
        raise ToolError("bad_params", "flip reads one person's limbs the other way: pass that person alone")
    if several:
        got = _mod("scene_people").scene_from_people(size, people, points=points, **kw)
        figures = got.get("main", []) + got.get("crowd", [])
    else:
        got = _mod("scene_picture").scene_from_picture(size, people, points=points, **kw)
        figures = got.get("figures", [])
    scene = got["scene"]
    if flip:
        if not figures:
            raise ToolError("refused", "no figure was fitted, so there is nothing to flip")
        known = sorted((figures[0].get("segments") or {}))
        unknown = [k for k in flip if k not in known]
        if unknown:
            raise ToolError("bad_params", "no segment named %s" % ", ".join(map(repr, unknown)), "segments: " + ", ".join(known))
        flipped = _mod("scene_fit").flip(figures[0], list(flip))
        # the other reading is fitted in the same world as the first, so a copy of its node drops into the
        # picture's scene; a ground taken from the feet shifted the first reading's node, and shifts this one too
        scene = json.loads(json.dumps(_plain(got["scene"], limit=None)))
        new = json.loads(json.dumps(_plain(flipped["node"], limit=None)))
        shift = (got.get("ground") or {}).get("shift")
        if shift:
            new.setdefault("transform", {}).setdefault("translate", [0.0, 0.0, 0.0])
            new["transform"]["translate"][1] = round(new["transform"]["translate"][1] + shift, 6)
        scene["nodes"] = [new if n.get("id") == new.get("id") else n for n in scene["nodes"]]
        figures = [flipped]
    full = _out(root, p.get("save_scene"), "out/picture_scene.json")
    files = [_write_json(root, full, scene, "scene")]
    cam, ground = got["camera"], got.get("ground") or {}
    res = {"scene": files[0]["path"], "nodes": [n["id"] for n in scene["nodes"]],
           "camera": {"id": cam["record"]["id"], "source": cam.get("source"), "fov": _r(cam.get("fov"), 2), "pitch_deg": _r(cam.get("pitch_deg"), 2),
                      "roll_deg": _r(cam.get("roll_deg"), 2), "height": _r(cam.get("height"), 3), "reliable": cam.get("reliable")},
           "ground": {"found": ground.get("found"), "source": ground.get("source"), "reliable": ground.get("reliable")},
           "figures": [_figure_row(f) for f in figures]}
    if several:
        res["mode"] = got.get("mode")
        res["people"] = [{k: q.get(k) for k in ("index", "role", "why", "node")} for q in got.get("people", [])]
        res["scale_hint"] = _r(got.get("scale_hint"), 3) if got.get("scale_hint") is not None else None
    cautions, assumed = _notes(got, cam, ground, *figures)
    lines = ["camera from %s: fov %s, pitch %s, height above the ground %s | reliable: %s" % (
                 cam.get("source"), _show(cam.get("fov")), _show(cam.get("pitch_deg")), _show(cam.get("height"), 3), bool(cam.get("reliable"))),
             "ground: %s" % (ground.get("source") or "not found")]
    if several:
        lines.append("%s: " % got.get("mode") + ", ".join("#%s %s" % (q["index"], q["role"]) for q in res["people"]))
    for f in res["figures"]:
        lines.append("%s: facing %s, stature %s (%s), off its joints %s head, depth read from: %s, ambiguous: %s%s" % (
            f["node"], f["facing"], f["stature"], f["stature_source"], f["off_joints_heads"],
            f["depth_kind"] or "nothing (no depth was given)", ", ".join(f["ambiguous"] or []) or "-",
            " | read the other way here: " + ", ".join(f["flipped"]) if f["flipped"] else ""))
    if not several and any(f["ambiguous"] for f in res["figures"]):
        lines.append("each ambiguous segment could tilt toward the viewer or away and draw the same picture. To read some the other way, "
                     "call picture_to_scene again with the same input and \"flip\": [segment names]; turnaround shows which reading looks right.")
    lines.append("scene written to %s" % res["scene"])
    return {"result": res, "summary": "\n".join(lines), "files": files, "cautions": cautions, "assumed": assumed}


def _op_picture_surfaces(root, p):
    ssu = _mod("scene_surfaces")
    points = _read_array(root, p["points"], "points")
    kw = {"step": int(p.get("step") or 4), "seed": int(p.get("seed") or 0)}
    if p.get("up") is not None:
        kw["up"] = [float(v) for v in p["up"]]
    if p.get("exclude") is not None:
        kw["exclude"] = _read_array(root, p["exclude"], "exclude", key="exclude") > 0.5
    got = ssu.surfaces(points, **kw)
    planes = [{k: _plain(q.get(k)) for k in ("id", "kind", "structure", "point", "normal", "tilt_from_up_deg", "share", "rms_m", "extent_m")}
              for q in got["planes"]]
    objects = [{"id": o["id"], "share": o.get("share"), "box": _plain(o.get("box")), "depth_m": _plain(o.get("depth_m"))} for o in got["objects"]]
    lines = ["%d plane(s), %d object(s) (camera frame, metres; sizes are relative unless a known size fixes the scale)" % (len(planes), len(objects))]
    lines += ["  plane %s: %s%s, %.0f %% of the picture, rms %.3f m" % (q["id"], q["kind"], " (structure)" if q["structure"] else "",
                                                                     100 * q["share"], q["rms_m"]) for q in planes]
    lines += ["  object %s: box %s m" % (o["id"], _r(o["box"]["size"], 2)) for o in objects]
    return {"result": {"planes": planes, "objects": objects, "up": _plain(got.get("up")), "dropped": _plain(got.get("dropped"))},
            "summary": "\n".join(lines)}


def _op_figure_mesh(root, p):
    sp, ss, sm = _mod("scene_project"), _mod("scene_solid"), _mod("scene_mesh")
    sc = _valid_scene(root, p)
    p2 = dict(p, scene=sc)
    sc, node = _figure_scene(root, p2)
    g = sp.evaluate(sc).geom[node]
    if g.get("names") is None:
        raise ToolError("bad_input", "node %r is not a jointed figure" % node)
    joints = dict(zip(g["names"], g["points"].tolist()))
    surface = p.get("surface") or "shells"
    if surface != "shells":
        return _figure_mesh_welded(root, p, sc, node, joints, surface)
    solids = ss.figure_solids(joints, build=float(p.get("build") or 1.0))
    mesh = sm.mesh_of(solids, detail=int(p.get("detail") or 16))
    chk = sm.check(mesh)
    textures = None
    cautions, assumed = [], ["the body is a mannequin of simple solids fitted to the joints (hands and feet are plain blocks): no clothes, hair, fingers or face"]
    res = {"node": node, "surface": "shells", "vertices": int(len(mesh["vertices"])), "triangles": int(len(mesh["faces"])),
           "components": int(len(mesh.get("shells") or [])) or None,
           "watertight": bool(chk["watertight"]), "overlapping_shells": bool(chk["overlapping_shells"]),
           "bounds_height": _r(chk["bounds"][1][1] - chk["bounds"][0][1], 3), "parts": mesh.get("parts")}
    if chk["overlapping_shells"]:
        cautions.append("the parts are separate closed shells that overlap at the joints: fine for viewing, not one printable surface")
    if p.get("picture"):
        view = _view(sc, p)
        full = _inside(root, p["picture"], "picture")
        try:
            image = sm.read_png(full)
        except (OSError, ValueError) as e:
            raise ToolError("bad_input", "picture: cannot read %s as PNG (%s)" % (p["picture"], e))
        cam = sp.build_camera(next(c for c in sc["cameras"] if c["id"] == view), sc)
        textures = sm.bake(mesh, image, cam, size=int(p.get("texture_size") or 1024))
        res["texture"] = {"seen_share": _r(textures["coverage"]["share"], 3), "filled": _plain(textures.get("filled"))}
        assumed.append("the unseen side takes its colour from the seen side (mirrored): it is a guess, not a reading")
    out_dir = p.get("out_dir") or "out"
    name = p.get("name") or node
    files = []
    for fmt in _formats(p):
        full = _out(root, os.path.join(out_dir, "%s.%s" % (name, fmt)), None)
        if fmt == "glb":
            sm.to_glb(mesh, full, textures=textures, name=name, skeleton={"joints": joints})
            files.append(_file(root, full, "glb"))
        elif fmt == "stl":
            sm.to_stl(mesh, full)
            files.append(_file(root, full, "stl"))
        elif fmt == "obj":
            for path in sm.to_obj(mesh, full, textures=textures, name=name):
                files.append(_file(root, path, os.path.splitext(path)[1].lstrip(".") or "obj"))
        else:
            raise ToolError("bad_params", "no format %r" % fmt, "formats: glb, stl, obj")
    return {"result": res, "files": files, "cautions": cautions, "assumed": assumed,
            "summary": "%d vertices, %d triangles, watertight: %s, %s m from lowest to highest point "
                       "(the posed figure's extent, not its stature)\nwrote %s" % (
                res["vertices"], res["triangles"], res["watertight"], res["bounds_height"], ", ".join(f["path"] for f in files))}


def _figure_mesh_welded(root, p, sc, node, joints, surface):
    """figure_mesh with surface "welded" (one closed surface in the scene's pose) or "rigged" (one closed surface
    welded in an A-pose rest, smooth-skinned, the GLB bound in that rest; STL/OBJ carry it posed as in the scene)."""
    sm, ss, sa, sw = _mod("scene_mesh"), _mod("scene_solid"), _mod("scene_asset"), _mod("scene_weld")
    voxel = float(p.get("voxel") or sw.DEFAULT_VOXEL)
    if not 0.004 <= voxel <= 0.05:
        raise ToolError("bad_params", "voxel must be from 0.004 to 0.05 metres, got %r" % voxel,
                        "0.01 (the default) gives about 50,000 triangles for a standing figure")
    build = float(p.get("build") or 1.0)
    shape = next((n.get("shape") or {}) for n in sc.get("nodes", []) if n.get("id") == node)
    cautions, assumed = [], ["the body is a mannequin of simple solids fitted to the joints (hands and feet are plain blocks): "
                             "no clothes, hair, fingers or face",
                             "UVs are a cylindrical projection about the vertical axis: enough for a material, not an atlas"]
    if surface == "welded":
        solids = sa.bridge_solids(ss.figure_solids(joints, build=build), joints)
        w = sw.weld(solids, voxel=voxel)
        mesh = sa.as_mesh(w["vertices"], w["faces"], sw.cylindrical_uvs(w["vertices"]), solids)
        static, skeleton, topo = mesh, {"joints": joints}, w["topology"]
        res = {"surface": "welded", "weld": {"voxel": w["voxel"], "grid": w["grid"], "max_off_mm": w["max_off_mm"]}}
        assumed.append("the GLB's skin is rigid (each vertex follows one part), bound in the scene's pose")
    elif surface == "rigged":
        r = sw.rigged_figure(joints, stature=shape.get("stature"), build=build, voxel=voxel)
        mesh, static, skeleton = r["rest_mesh"], r["posed_mesh"], r["skeleton"]
        topo = r["weld"]["topology"]
        q = r["quality"]
        res = {"surface": "rigged", "weld": {"voxel": r["weld"]["voxel"], "grid": r["weld"]["grid"], "max_off_mm": r["weld"]["max_off_mm"]},
               "rest": "A-pose, feet on the origin, facing +z", "posed": {
                   "closed": r["posed_topology"]["closed"], "components": r["posed_topology"]["components"],
                   "folded_faces": q["flipped_faces"], "folded_share": _r(q["flipped_faces"] / max(q["faces"], 1), 4),
                   "pose_back_mm": q["pose_back_mm"]}}
        if q["flipped_faces"]:
            cautions.append("re-posed from the rest into the scene's pose, %d of %d faces fold over (linear blend skinning at "
                            "bent joints): an engine shows the same" % (q["flipped_faces"], q["faces"]))
        assumed.append("the GLB is bound in the A-pose rest with smooth weights (4 per vertex); STL/OBJ hold the surface posed as in the scene")
    else:
        raise ToolError("bad_params", "no surface %r" % surface, "surface: shells (default), welded, rigged")
    res.update({"node": node, "vertices": int(len(mesh["vertices"])), "triangles": int(len(mesh["faces"])),
                "closed": bool(topo["closed"]), "components": int(topo["components"]), "genus": topo["genus"],
                "nonmanifold_edges": int(topo["nonmanifold_edges"])})
    if not topo["closed"] or topo["components"] != 1:
        cautions.append("the weld is not one closed surface here (%d component(s), %d non-manifold edge(s)): parts that "
                        "touch or nearly touch in this pose; a smaller voxel, or surface \"rigged\" (welded with the limbs "
                        "apart), avoids it" % (topo["components"], topo["nonmanifold_edges"]))
    colours = None
    if p.get("picture"):
        colours = _bake_colours(root, p, sc, static, res, cautions, assumed)
    out_dir = p.get("out_dir") or "out"
    name = p.get("name") or "%s_%s" % (node, surface)      # not the shells' default name: one export must not overwrite another
    res["weld"]["tries"] = (r["weld"] if surface == "rigged" else w)["tries"]
    files = []
    for fmt in _formats(p):
        full = _out(root, os.path.join(out_dir, "%s.%s" % (name, fmt)), None)
        if fmt == "glb":
            sm.to_glb(mesh, full, name=name, skeleton=skeleton, colours=colours)
            files.append(_file(root, full, "glb"))
        elif fmt == "stl":
            sm.to_stl(static, full)
            files.append(_file(root, full, "stl"))
            if colours is not None:
                cautions.append("STL has no colour: the colours are in the GLB and OBJ only")
        elif fmt == "obj":
            for path in sm.to_obj(static, full, name=name, colours=colours):
                files.append(_file(root, path, os.path.splitext(path)[1].lstrip(".") or "obj"))
        else:
            raise ToolError("bad_params", "no format %r" % fmt, "formats: glb, stl, obj")
    return {"result": res, "files": files, "cautions": cautions, "assumed": assumed,
            "summary": "%s surface: %d vertices, %d triangles, one closed surface: %s (%d component(s), genus %s)%s\nwrote %s" % (
                surface, res["vertices"], res["triangles"], res["closed"] and res["components"] == 1, res["components"],
                _show(res["genus"], 0),
                ("; re-posed into the scene's pose: %d folded faces (%.1f %%)" % (res["posed"]["folded_faces"], 100 * res["posed"]["folded_share"]))
                if surface == "rigged" else "", ", ".join(f["path"] for f in files))
            + ("\ncolours (COLOR_0, per vertex) from the picture through camera %s: %.0f %% of the vertices seen, the rest filled "
               "from their neighbours" % (res["colours"]["view"], 100 * res["colours"]["seen_share"]) if "colours" in res else "")}


def _formats(p):
    """figure_mesh's formats, read as written: "GLB", ".glb" and "glb" are one format (a string alone is a list of one)."""
    f = p.get("formats") or ["glb"]
    return [str(x).strip().lower().lstrip(".") for x in (f if isinstance(f, list) else [f])]


def _bake_colours(root, p, sc, posed, res, cautions, assumed):
    """The picture's colours onto a welded/rigged surface, one per vertex (scene_bake's vertex_colour baker, through
    its seam, network-free bakers only). Baked on the surface AS POSED in the scene (`posed`: the picture shows that
    pose); a rigged asset's rest mesh has the same vertices in the same order, so the colours carry over as they are."""
    sm, sp, sb = _mod("scene_mesh"), _mod("scene_project"), _mod("scene_bake")
    view = _view(sc, p)
    full = _inside(root, p["picture"], "picture")
    try:
        image = sm.read_png(full)
    except (OSError, ValueError) as e:
        raise ToolError("bad_input", "picture: cannot read %s as PNG (%s)" % (p["picture"], e))
    cam = sp.build_camera(next(c for c in sc["cameras"] if c["id"] == view), sc)
    parts = None
    if posed.get("part") is not None and posed.get("parts") is not None:
        parts = [posed["parts"][i] for i in posed["part"]]
    out = sb.bake({"vertices": posed["vertices"], "faces": posed["faces"], "parts": parts}, image, cam,
                  method="vertex_colour", allow_network=False)
    rep = out["report"]
    cov = rep["coverage"]
    unseen_parts = sorted(k for k, v in (cov.get("by_part") or {}).items() if v == 0)
    res["colours"] = {"method": out["method"], "attribute": "COLOR_0", "view": view,
                      "seen_share": _r(cov["seen_share"], 3), "filled_share": _r(cov["filled_share"], 3),
                      "why_unseen": rep["why_unseen"], "parts_not_seen": unseen_parts}
    if cov["seen"] == 0:
        cautions.append("no vertex of the figure is seen by camera %s in this picture: every colour is grey; check that "
                        "the picture is the one this camera took and that the figure is in its frame" % view)
    elif cov["seen_share"] < 0.15:
        cautions.append("only %.0f %% of the surface is seen in the picture; the rest is filled from it" % (100 * cov["seen_share"]))
    assumed.append("colours: %.0f %% of the vertices read the picture; the rest (the far side, hidden and grazing parts) "
                   "take the colour of their seen neighbours: a guess, not a reading" % (100 * cov["seen_share"]))
    return out["attributes"]["COLOR_0"]


def _op_adherence(root, p):
    sl = _mod("scene_layout")
    plan = _read_json(root, p.get("plan"), "plan")
    if isinstance(plan, dict) and "elements" in plan:
        figures = [e for e in plan["elements"] if e.get("keypoints")]
        if p.get("element"):
            figures = [e for e in figures if e.get("id") == p["element"]]
        if len(figures) != 1:
            raise ToolError("bad_params", "the plan holds %d elements with joints: name one with `element`" % len(figures))
        plan = figures[0]
    found = _read_json(root, p.get("found"), "found")
    if isinstance(found, dict) and "keypoints" in found:
        found = found["keypoints"]
    score = _plain(sl.adherence(plan, found))
    return {"result": score, "summary": "%s of %s joints placed, mean %s head off | face found: %s" % (
        score.get("placed"), score.get("compared"), score.get("mean_off_heads"), score.get("face_found"))}


def _op_measure_data(root, p):
    import numpy as np
    nd = _mod("scene_nd")
    X = _read_array(root, p.get("rows"), "rows", key="rows")
    if X.ndim != 2 or X.shape[0] < 3:
        raise ToolError("bad_input", "rows must be a table: at least 3 rows of equal length, got shape %s" % (list(X.shape),))
    if p.get("standardize"):
        sd = X.std(axis=0, ddof=1)
        X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    pca = nd.pca(X)
    res = {"rows": int(X.shape[0]), "columns": int(X.shape[1]), "rank": int(pca["rank"]),
           "ratio": _r(pca["ratio"].tolist(), 4), "components": _r(pca["components"][:3].tolist(), 3)}
    rng = np.random.default_rng(int(p.get("seed") or 0))
    shuffled = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    res["shuffled_control_ratio"] = _r(nd.pca(shuffled)["ratio"].tolist(), 4)
    lines = ["variance by direction: %s" % res["ratio"][:6], "the same after shuffling each column (no structure): %s" % res["shuffled_control_ratio"][:6]]
    k = min(3, int(pca["rank"]))
    if p.get("hull") and k >= 2:
        try:
            h = nd.hull((X - pca["mean"]) @ pca["components"][:k].T)
            res["hull"] = {"dim": k, "volume": _r(h["volume"], 4), "vertices": int(h["n_vertices"])}
            lines.append("convex hull in the first %d directions: volume %s, %d vertices" % (k, res["hull"]["volume"], res["hull"]["vertices"]))
        except ImportError:
            raise ToolError("unavailable", "the hull needs scipy")
    files = []
    if p.get("save_points"):
        cam = nd.pca_camera(X, size=_pair(p.get("size") or [800, 800], "size"))
        full = _out(root, p["save_points"], None)
        files.append(_write_json(root, full, {"points_px": cam.project(X), "note": "y grows down"}, "points"))
    return {"result": res, "summary": "\n".join(lines), "files": files}


LIMITS = """What this library measurably does not do (state these when you pass its results on).

Structure only. It draws boxes, joints, wireframes and simple meshes. A picture needs an image model.
Perception is the caller's. Joints come from a pose detector and depth from a depth model that YOU run;
  the library reads their output. With joints alone the depth of every limb is a choice between two
  readings (`ambiguous` lists them); a metric point map decides most of them, a relative depth map fewer.
One picture, one viewpoint. What the camera did not see is not recovered: the back of a figure's colour
  is mirrored (shells' texture) or carried round from the seen neighbours (welded/rigged vertex colours),
  an object's far side is closed flat. The picture's lighting is baked into the colour.
The figure is a jointed mannequin with average proportions unless a fit measures them: no clothes, hair,
  fingers, toes or face, no spine bend, no shoulder shrug. Loose clothing and held objects read as body.
A camera from straight lines is reliable on clean architecture and unreliable on pictures of people;
  it says so (`reliable`, `cautions`). Prefer a camera from a point map.
The ground is the dominant level surface. In a waist-up picture that can be a table or counter top.
A metric depth model's scale is loose on generated pictures: sizes are relative unless a known size fixes them.
Several people: each is fitted alone (no reasoning about who hides whom); a crowd's back rows are
  reported as present, not fitted.
Surfaces: planes and boxes, no categories; curved things come out as several planes or one box.
Meshes: the simple mesh is separate closed shells that overlap at the joints; surface "welded"/"rigged" is
  one closed surface with cylindrical UVs (no texture atlas: a picture colours it per vertex, about 1 cm apart).
"""


SCENE_JSON_EXAMPLE = {
    "schema": "crane-scene/1", "dim": 3, "id": "room",
    "nodes": [
        {"id": "floor", "shape": {"type": "plane", "size": [6, 6], "axes": [0, 2]}, "kind": "mask"},
        {"id": "table", "shape": {"type": "box", "size": [1.2, 0.75, 0.8], "anchor": "base"}, "caption": "A wooden table."},
        {"id": "ann", "shape": {"type": "skeleton", "rig": "body18", "stature": 1.7, "pose": {}},
         "transform": {"translate": [1.1, 0, 0.2], "rotate": {"euler": {"yaw": -40}}}, "caption": "A woman standing by the table."},
    ],
    "cameras": [{"id": "main", "pose": {"eye": [3.0, 1.6, 4.0], "target": [0.4, 0.7, 0.0]}, "lens": "gnomonic", "fov": 45,
                 "image": {"w": 1024, "h": 1024}}],
}

SCENE_JSON = """Writing a scene as JSON (for scene_check, scene_project, figure_view, turnaround, figure_mesh).

PASS IT AS {"scene": <the record>}: every operation takes the record under its "scene" parameter (or
the path of a JSON file holding it), never as the parameters themselves.

A complete scene record (also returned as result.example):

""" + json.dumps(SCENE_JSON_EXAMPLE, indent=1) + """

THE WORLD   metres; x to the right, y UP, z toward the default viewer. "dim": 3. "schema" is exactly "crane-scene/1".
A NODE      {"id", "shape", "transform", "caption", "kind", "parent"}; only id is required.
  transform {"translate": [x, y, z], "rotate": {"euler": {"yaw", "pitch", "roll"}} (degrees; yaw turns about the up
            axis, a positive yaw turns a thing toward ITS OWN left), "scale": number}.
            NOT "translate" beside "shape": it goes inside "transform".
  parent    another node's id: this node then moves and turns with it.
  kind      "mask" keeps a floor or a wall out of a layout while still drawing it; leave it out otherwise.
SHAPES      {"type": "box", "size": [x, y, z], "anchor": "base" (stands on its origin) | "centre"}
            {"type": "ellipsoid", "radii": [x, y, z], "anchor": "centre" | "base"}
            {"type": "capsule", "a": [x, y, z], "b": [x, y, z], "radius": r}
            {"type": "plane", "size": [a, b], "axes": [0, 2]}        (axes 0 and 2: a floor)
            {"type": "points", "points": [[x, y, z], ...], "names": [...]}
            {"type": "wire", "points": [[x, y, z], ...], "edges": [[i, j], ...]}
A FIGURE    a "skeleton" shape. Do not write its pose by hand: call figure_poses {"pose": "sit"} and put the returned
            result.shape into the node as its "shape" ("pose": {} is the rest pose, standing). A figure stands on its
            node's origin and faces +z until the node is turned.
A CAMERA    {"id", "pose": {"eye": [x, y, z], "target": [x, y, z]}, "lens": "gnomonic", "fov": degrees,
            "image": {"w": pixels, "h": pixels}}. NOT "w" and "h" beside "fov": they go inside "image".
            A camera an operation returns may give its pose as {"eye", "matrix"} (the rows are the camera's
            right, down and forward axes) and "f" (pixels) in place of "fov": use it as it is.
            Every camera is a view: pass its id as `view`.
THEN        scene_check tells you every problem and its fix. scene_project gives each thing's box in the picture.
"""


def _S(props, required=()):
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False}


_SCENE = {"type": ["object", "string"], "description": "a scene record, or the path of its JSON file"}
_NODE = {"type": "string", "description": "the node to use (default: the scene's only figure)"}
_POSE = {"type": "string", "description": "a named pose instead of a scene (figure_poses lists them); default stand"}
_SIZE = {"type": "array", "description": "the picture's [width, height] in pixels"}
_PNG = {"type": "string", "description": "also write a drawing to this path (needs Pillow)"}
_POINTS = {"type": ["string", "array"], "description": "the picture's point map: a .npy/.npz file, (H, W, 3) metres in the camera's frame"}

OPS = {}


def _op(name, summary, handler, schema, doc):
    OPS[name] = {"name": name, "summary": summary, "handler": handler, "schema": schema, "doc": doc}


_op("help", "what this tool does; a reference for one operation or one subject", _op_help,
    _S({"topic": {"type": "string", "description": "overview (default), conventions, limits, an operation name, or a library subject"}}),
    "Start here. `overview` lists the operations and the subjects; `scene` is the reference for writing a scene record.")
_op("versions", "the versions in use, and which optional packages are present", _op_versions, _S({}),
    "Use it to check an installation.")
_op("scene_check", "check a scene record: every problem, in words", _op_scene_check,
    _S({"scene": _SCENE}, ["scene"]),
    "A scene is a JSON record: nodes (shapes placed and turned), cameras, views. This says whether it is valid and "
    "lists every problem with the place it was found and the fix. `ok` only says the check ran: the verdict is "
    "`result.valid`. To write a scene, read help topic scene_json first.")
_op("scene_project", "a scene through one of its cameras: a box per thing, joints per figure, far to near", _op_scene_project,
    _S({"scene": _SCENE, "view": {"type": "string", "description": "a camera or view id (default: the first)"},
        "size": dict(_SIZE, description="draw at this [width, height] instead of the camera's own"),
        "keypoints": {"type": "boolean", "description": "include each figure's joints (default true)"},
        "save_record": {"type": "string", "description": "write the LAYOUT (the page record a renderer takes as its layout, every field) to this path"},
        "svg": {"type": "string", "description": "also write a wireframe drawing to this path"}, "png": _PNG}, ["scene"]),
    "Returns the elements in paint order with their boxes in picture pixels (y down), and for a figure what the camera sees "
    "of it: facing, where its own left lands, what the head shows, which parts are hidden. The summary is a table.")
_op("figure_poses", "the named poses; or one pose as a figure shape to put into a scene", _op_figure_poses,
    _S({"pose": {"type": "string", "description": "a pose name; leave out to list them all"},
        "stature": {"type": "number", "description": "height in metres (default 1.75)"},
        "overrides": {"type": "object", "description": "joint directions to change, e.g. {\"l_elbow\": [0.1, -0.2, 1]} (help topic: poses)"}}),
    "Without `pose`: every pose with a one-line description. With it: the shape record for a scene node, and warnings "
    "about directions a body cannot take.")
_op("figure_view", "a posed figure seen from a chosen side, landing in a box of a page: boxes, joints, words", _op_figure_view,
    _S({"scene": dict(_SCENE, description="a scene holding the figure (or use `pose`)"), "node": _NODE, "pose": _POSE,
        "stature": {"type": "number", "description": "with `pose`: height in metres"},
        "overrides": {"type": "object", "description": "with `pose`: joint directions to change"},
        "caption": {"type": "string", "description": "with `pose`: what the figure is, carried onto its element"},
        "parts": {"type": "object", "description": "with `pose`: captions per body part, e.g. {\"head\": \"...\"}"},
        "slot": {"type": "array", "description": "[x0, y0, x1, y1] on the page where the figure must land (default: the page inset 5 %)"},
        "frame": dict(_SIZE, description="the page's [width, height] (default [832, 1216])"),
        "yaw": {"type": "number", "description": "where the viewer stands, in degrees: 0 front, 90 the figure's own left side, 180 behind, 270 its own right side; "
                                           "three-quarter = the diagonals: 45/315 three-quarter front, 135/225 three-quarter behind"},
        "pitch": {"type": "number", "description": "degrees above level"},
        "distance": {"type": "number", "description": "how near the viewer stands (sets the perspective); default: far enough to fill the slot"},
        "fov": {"type": "number", "description": "field of view in degrees (default 40)"},
        "lens": {"type": "string", "description": "gnomonic (pinhole, default), equidistant (fisheye), and others (help topic: kernel)"},
        "align": {"type": "string", "enum": ["bottom", "centre", "center", "top", "left", "right"], "description": "where in the slot (default bottom: standing on its lower edge)"},
        "fill": {"type": "number", "description": "share of the slot to fill (default 1.0)"},
        "save_scene": {"type": "string", "description": "write the 3D scene with its new camera to this path (a scene record, NOT a layout)"},
        "save_record": {"type": "string", "description": "write the LAYOUT (the page record {\"elements\": [...]} a renderer takes as its layout) to this path"},
        "png": _PNG}),
    "The layout operation. The viewpoint is kept and only the picture's scale and centre change, so the figure lands in the "
    "slot exactly and its perspective is the one you asked for. The answer holds the element (box, joints, head size), the "
    "figure's facing and which parts are hidden, and one sentence describing the view for a caption.")
_op("turnaround", "one figure from several sides: what each view shows and hides", _op_turnaround,
    _S({"scene": dict(_SCENE, description="a scene holding the figure (or use `pose`)"), "node": _NODE, "pose": _POSE,
        "stature": {"type": "number", "description": "with `pose`: height in metres"},
        "overrides": {"type": "object", "description": "with `pose`: joint directions to change"},
        "yaws": {"type": "array", "description": "viewer positions in degrees (default every 45)"},
        "pitch": {"type": "number", "description": "degrees above level (default 10)"},
        "size": dict(_SIZE, description="each view's [width, height] (default [832, 1216])"),
        "keypoints": {"type": "boolean", "description": "include the joints of every view (default false)"},
        "png": dict(_PNG, description="also write a contact sheet of the views to this path (needs Pillow)")}),
    "Every view's elements carry the same entity id, so one thing can be followed round. Use it for character sheets and "
    "to choose a viewpoint before figure_view.")
_op("camera_from_lines", "the camera of a picture from its straight line segments", _op_camera_from_lines,
    _S({"segments": {"type": ["array", "string"], "description": "[[x0, y0, x1, y1], ...] in pixels, or the path of that JSON; at least 8"},
        "size": _SIZE, "fov_hint": {"type": "number", "description": "a field of view to fall back on when the lines cannot fix it"},
        "seed": {"type": "integer", "description": "for the random search (default 0)"}}, ["segments", "size"]),
    "Finds up to three families of converging lines and the camera they imply. Read `reliable` and the cautions: on "
    "pictures of people and of nature it is usually not reliable, and a point map is the better source.")
_op("camera_from_vanishing_points", "a camera from where the vanishing points are: one-, two- or three-point perspective by design or by measurement",
    _op_camera_from_vanishing_points,
    _S({"vanishing": {"type": "object", "description": "{\"+x\": [x, y], \"-z\": [x, y], \"y\": null}: for each world axis, the picture point where lines "
                                                         "running toward that end of it converge; null when they stay parallel on the page. All three axes, each once"},
        "size": _SIZE, "center": {"type": "array", "description": "the principal point [x, y], when known (default: the middle of the picture)"},
        "f": {"type": "number", "description": "the focal length in pixels, when known (one-point perspective needs it)"},
        "exact": {"type": "boolean", "description": "true: refuse unless the points agree exactly (a construction). Default false: the nearest camera, with what it cost"},
        "eye": {"type": "array", "description": "where the eye is [x, y, z] (default: framing the scene's things when `scene` is given, else the origin); or give target and distance"},
        "target": {"type": "array", "description": "a world point to look at, with `distance`"}, "distance": {"type": "number", "description": "how far the eye is from `target`"},
        "id": {"type": "string", "description": "the camera's id (default vanishing)"},
        "scene": dict(_SCENE, description="a scene to add the camera to (optional)"),
        "save_scene": {"type": "string", "description": "with `scene`: where to write it (default out/scene_with_camera.json)"}}, ["vanishing", "size"]),
    "The artist's set-up run backwards: decide where the vanishing points go and get the camera that draws that perspective. "
"World axes: x to the right, y up, z toward a front viewer; \"-z\" is the far end of the depth axis. An axis given as null "
    "(verticals that stay vertical) puts the principal point ON the line through the other two points, wherever the picture's middle is. Points read off a "
    "picture never agree exactly, so by default the nearest camera is fitted and the answer says how far each point was moved. "
    "For the camera of a photograph prefer picture_to_scene with a point map, or camera_from_lines.")
_op("picture_to_scene", "joints (and depth) read from a picture -> a scene: camera, ground, posed figures", _op_picture_to_scene,
    _S({"size": _SIZE,
        "people": {"type": ["array", "object", "string"], "description": "[{\"keypoints\": {\"nose\": [x, y], ...}}, ...] or the path of that JSON"},
        "openpose": {"type": ["object", "array", "string"], "description": "instead of `people`: an OpenPose-format detector output, or its path"},
        "points": dict(_POINTS, description=_POINTS["description"] + " (optional; without it depth is a choice)"),
        "nearness": {"type": ["string", "array"], "description": "a relative depth map (H, W), larger = nearer, when there is no point map"},
        "segments": {"type": ["array", "string"], "description": "line segments, for a camera when there is no point map"},
        "fov": {"type": "number", "description": "the field of view across the longer side, if known"},
        "flip": {"type": "array", "description": "one person only: names from a previous answer's `ambiguous`, to read those segments the other way in depth. "
                                                "A segment is named by the joint it starts at: l_elbow is the left forearm, l_hip the left thigh"},
        "save_scene": {"type": "string", "description": "where to write the scene (default out/picture_scene.json)"}}, ["size"]),
    "You run the detector and the depth model; this turns their output into a scene. One person: a full fit. Several: each "
    "is judged main, crowd or rejected, with the reason. The answer says where the camera and ground came from, how far "
    "each fitted figure is from its joints (in head heights), and which limbs could be read two ways. The scene is "
    "written to a file; pass its path to figure_view, turnaround, scene_project or figure_mesh.")
_op("picture_surfaces", "planes and objects of a picture from its point map", _op_picture_surfaces,
    _S({"points": _POINTS, "exclude": {"type": ["string", "array"], "description": "an (H, W) mask of pixels to leave out (people)"},
        "up": {"type": "array", "description": "the up direction in the camera's frame, if known (default: found from the ground)"},
        "step": {"type": "integer", "description": "use every n-th pixel (default 4)"},
        "seed": {"type": "integer", "description": "for the random search (default 0)"}}, ["points"]),
    "Floors, walls and table tops as planes with their extents; what stands off them as oriented boxes. Camera frame, metres.")
_op("figure_mesh", "a figure of a scene as a mesh file (GLB, STL, OBJ), optionally textured from the picture", _op_figure_mesh,
    _S({"scene": _SCENE, "node": _NODE, "view": {"type": "string", "description": "with `picture`: the camera that took it (default: the first)"},
        "picture": {"type": "string", "description": "a PNG taken by the scene's camera (`view`) to colour the mesh from: "
                                                   "shells get a texture image; welded and rigged get a colour per vertex (glTF COLOR_0)"},
        "formats": {"type": "array", "description": "any of glb, stl, obj (default [glb])"},
        "out_dir": {"type": "string", "description": "where to write (default out)"}, "name": {"type": "string", "description": "file name stem (default: the node id)"},
        "detail": {"type": "integer", "description": "mesh density (default 16)"}, "build": {"type": "number", "description": "girth factor (default 1.0)"},
        "surface": {"type": "string", "enum": ["shells", "welded", "rigged"],
                    "description": "shells (default): one closed shell per body part, overlapping; welded: ONE closed surface in the "
                                   "scene's pose; rigged: one closed surface in an A-pose rest with smooth skin weights (a game-engine asset)"},
        "voxel": {"type": "number", "description": "welded/rigged: grid step in metres (default 0.01)"},
        "texture_size": {"type": "integer", "description": "texture side in pixels (default 1024)"}}, ["scene"]),
    "The figure as simple solids with a skeleton, readable by a glTF viewer; surface \"rigged\" welds it into one closed "
    "surface bound in an A-pose with smooth skin weights. A mannequin, not a character model: see help topic limits.")
_op("adherence", "does a picture's detected pose match the planned one: a score in head heights", _op_adherence,
    _S({"plan": {"type": ["object", "string"], "description": "the planned element (from figure_view or scene_project), a record holding it, or its path"},
        "element": {"type": "string", "description": "which element of the record, when it holds several figures"},
        "found": {"type": ["object", "string"], "description": "the joints a detector found: {\"nose\": [x, y], ...} or the path of that JSON"}}, ["plan", "found"]),
    "Compares joint by joint, scaled by the planned head size, so the score does not depend on how large the figure is drawn.")
_op("measure_data", "a table of numbers as points: variance by direction against a shuffled control, hull volume", _op_measure_data,
    _S({"rows": {"type": ["array", "string"], "description": "the table: rows of numbers, or a .npy/.npz/.json path"},
        "standardize": {"type": "boolean", "description": "scale every column to unit variance first"},
        "hull": {"type": "boolean", "description": "also the convex hull's volume in the first three directions"},
        "save_points": {"type": "string", "description": "write the rows as 2D picture points (first two directions) to this path"},
        "size": dict(_SIZE, description="with save_points: the picture's size (default [800, 800])"),
        "seed": {"type": "integer", "description": "for the shuffled control (default 0)"}}, ["rows"]),
    "The same camera machinery, pointed at data. The shuffled control is what the same numbers give when the columns are unrelated.")


# ---------------------------------------------------------------------------------------------------
# the door
# ---------------------------------------------------------------------------------------------------

def ops():
    """The operation names."""
    return list(OPS)


def call(op, params=None, root=None):
    """Run one operation. Never raises: the answer says what went wrong (see the module docstring)."""
    base = {"ok": False, "op": op, "version": _version()}
    inferred = None
    try:
        if op is None or op == "":
            fits = _ops_fitting(params)
            if len(fits) == 1:
                op = inferred = fits[0]
                base["op"] = op
            else:
                raise ToolError("unknown_op", "the call carried no operation name (no \"op\"); it arrived with parameters %s"
                                % _show_args(params),
                                ("these parameters fit %s: " % " or ".join(fits) if fits else "")
                                + 'put the name in "op", beside the parameters: {"op": "<operation>", ...the parameters...}; '
                                  "operations: " + ", ".join(OPS))
        if not isinstance(op, str) or op not in OPS:
            raise ToolError("unknown_op", "no operation %r" % (op,), _nearest(op, OPS, "operations"))
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ToolError("bad_params", "the parameters must be one JSON object")
        _check_params(OPS[op], params)
        got = OPS[op]["handler"](_root(root), params)
        summary = got.get("summary") or ""
        if len(summary) > MAX_SUMMARY and not got.get("uncut"):
            summary = summary[:MAX_SUMMARY] + "\n... (%d more characters: ask for the file)" % (len(summary) - MAX_SUMMARY)
        assumed = got.get("assumed") or []
        if inferred:
            assumed = ["op: not given; ran %s, the only operation that takes these parameters (say \"op\" to be sure)" % inferred] + assumed
        return {"ok": True, "op": op, "version": base["version"], "summary": summary, "result": _plain(got.get("result")),
                "files": got.get("files") or [], "cautions": got.get("cautions") or [], "assumed": assumed}
    except ToolError as e:
        err = {"kind": e.kind, "message": e.message}
        if e.hint:
            err["hint"] = e.hint
        return dict(base, error=err)
    except ImportError as e:
        return dict(base, error={"kind": "unavailable", "message": "a package this operation needs is absent: %s" % e,
                                 "hint": "numpy and scipy are required; Pillow only for PNG drawings"})
    except (ValueError, KeyError, TypeError, IndexError) as e:
        # the library refuses with a sentence; a KeyError or TypeError is usually data of the wrong form
        kind = "refused" if isinstance(e, ValueError) else "bad_input"
        msg = str(e) if isinstance(e, ValueError) else "%s: %s" % (type(e).__name__, e)
        return dict(base, error={"kind": kind, "message": msg, "hint": "help {\"topic\": %s} describes the parameters" % json.dumps(op)})
    except Exception as e:      # noqa: BLE001: the door never raises; an unknown failure is reported as one
        return dict(base, error={"kind": "internal", "message": "%s: %s" % (type(e).__name__, e)})


def _ops_fitting(params):
    """The operations (never versions) that take every parameter given and have all they require: the
    one the caller meant, when a weak caller left out "op" (one small model sent picture_to_scene's
    parameters without "op" 42 times in a row while saying it had set it)."""
    if not isinstance(params, dict) or not params:
        return []
    out = []
    for name, o in OPS.items():
        if name == "versions":
            continue                                   # takes nothing, so it would fit any empty call
        props = o["schema"]["properties"]
        if all(k in props for k in params) and all(params.get(k) is not None for k in o["schema"].get("required", [])):
            out.append(name)
    return out


def _show_args(params, limit=200):
    try:
        text = json.dumps(params, default=str)
    except (TypeError, ValueError):
        text = repr(params)
    return text if len(text) <= limit else text[:limit] + "... (%d characters)" % len(text)


def single_arguments(arguments):
    """(op, params) from a single-tool call, read generously: {"op", "params": {...}} as documented, the
    operation's parameters given beside "op" instead of under "params", or "op" put inside "params".
    Anything that still names no operation goes to call() as op None, whose error says so."""
    arguments = arguments if isinstance(arguments, dict) else {}
    op = arguments.get("op")
    params = arguments.get("params")
    rest = {k: v for k, v in arguments.items() if k not in ("op", "params")}
    if isinstance(params, dict):
        if op is None and isinstance(params.get("op"), str):
            params = dict(params)
            op = params.pop("op")
            if isinstance(params.get("params"), dict) and len(params) == 1:
                params = params["params"]
        params = dict(rest, **params) if rest else params
    elif params is None:
        params = rest
    return op, params


def describe(mode="multi", prefix="s3d_"):
    """The operations as tool definitions: [{"name", "description", "input_schema"}].

    mode "multi": one tool per operation (names carry `prefix`). mode "single": ONE tool that takes
    {"op", "params"}; its description lists the operations in a line each, and `help` gives the
    parameters of any of them on demand. Single costs a harness far less prompt for the catalogue."""
    if mode == "single":
        lines = ["Structure, not appearance: place and pose things in a 3D scene, see them through a camera as boxes and joints, "
                 "and turn a picture's detected joints and depth back into a scene. Loads no model, opens no network connection.",
                 "Call with {\"op\": name, \"params\": {...}} (the operation's parameters may also sit beside \"op\"). Operations:"]
        lines += ["- %s: %s" % (o["name"], o["summary"]) for o in OPS.values()]
        lines.append("First call op \"help\" with params {\"topic\": \"<operation>\"} to get that operation's parameters.")
        return [{"name": prefix.rstrip("_") or "structural3d", "description": "\n".join(lines),
                 "input_schema": _S({"op": {"type": "string", "enum": list(OPS), "description": "the operation"},
                                     "params": {"type": "object", "description": "its parameters (see op help)"}}, ["op"])}]
    if mode != "multi":
        raise ValueError("mode must be 'multi' or 'single'")
    return [{"name": prefix + o["name"], "description": o["summary"] + ". " + o["doc"], "input_schema": o["schema"]} for o in OPS.values()]


def dispatch(name, arguments, root=None, prefix="s3d_"):
    """Route a tool call that used a name from describe() (either mode) to call()."""
    arguments = arguments or {}
    if name == (prefix.rstrip("_") or "structural3d"):
        op, params = single_arguments(arguments)
        return call(op, params, root=root)
    if name.startswith(prefix) and name[len(prefix):] in OPS:
        return call(name[len(prefix):], arguments, root=root)
    return call(name, arguments, root=root)
