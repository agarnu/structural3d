"""Regenerates test/fixtures/scene_1125/valid.json and broken.json from priv/geometry/scene_record.py.

    python3 -I test/fixtures/scene_1125/make_fixtures.py

valid.json   {"scenes": [{"name", "note", "scene"}, ...]}: crane-scene/1 records built with the module's own builders,
             every one valid, and geometrically sensible: things within about 3 units of the origin, cameras 5 to 12
             units from what they look at, every camera that makes a 2D picture with an 832 x 1216 or 1024 x 1024
             image and an f or fov at which the things land in it. A later module projects every one of them.
broken.json  {"cases": [{"name", "code" | "codes", "from", "scene"}, ...]}: each a deep copy of the valid scene
             `from` with ONE thing broken (three in `three_at_once`), so that the valid scene is the control.

test/python/scene_record_test.py asserts both files are exactly what build_valid() / build_broken() return now, so a
hand edit that this file does not produce goes red. Change a scene here and re-run.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import scene_record as sr  # noqa: E402

PORTRAIT = (832, 1216)
SQUARE = (1024, 1024)


def cam(id, eye, target=(0, 0.8, 0), fov=50, size=PORTRAIT, **kw):
    """A camera that makes a 2D picture, scaled by fov unless f is given."""
    if "f" in kw:
        fov = None
    return sr.camera(id, eye, target, fov=fov, w=size[0], h=size[1], **kw)


def front(id="front", **kw):
    """The plain view: 7 units out on +z, a little above, looking at the middle of a 3-unit world."""
    return cam(id, [1.5, 2.0, 7.0], [0, 0.8, 0], **kw)


# a standing adult in body-18 joints (y up, facing +z, metres); l_/r_ are the figure's own left and right
STANDING = {"nose": [0.0, 1.62, 0.1], "neck": [0.0, 1.45, 0.0], "r_shoulder": [-0.2, 1.42, 0.0],
            "r_elbow": [-0.27, 1.15, 0.0], "r_wrist": [-0.3, 0.9, 0.05], "l_shoulder": [0.2, 1.42, 0.0],
            "l_elbow": [0.27, 1.15, 0.0], "l_wrist": [0.3, 0.9, 0.05], "r_hip": [-0.11, 0.95, 0.0],
            "r_knee": [-0.12, 0.5, 0.02], "r_ankle": [-0.12, 0.08, 0.0], "l_hip": [0.11, 0.95, 0.0],
            "l_knee": [0.12, 0.5, 0.02], "l_ankle": [0.12, 0.08, 0.0], "r_eye": [-0.035, 1.66, 0.08],
            "l_eye": [0.035, 1.66, 0.08], "r_ear": [-0.08, 1.64, 0.0], "l_ear": [0.08, 1.64, 0.0]}
BONES = [["neck", "nose"], ["neck", "r_shoulder"], ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"],
         ["neck", "l_shoulder"], ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"], ["neck", "r_hip"],
         ["r_hip", "r_knee"], ["r_knee", "r_ankle"], ["neck", "l_hip"], ["l_hip", "l_knee"], ["l_knee", "l_ankle"],
         ["nose", "r_eye"], ["r_eye", "r_ear"], ["nose", "l_eye"], ["l_eye", "l_ear"]]
CUBE = [[x, y, z] for x in (-1, 1) for y in (0, 2) for z in (-1, 1)]
CUBE_EDGES = [[i, j] for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
ROT_Y90 = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]          # a quarter turn about y (z toward x)


def crate(**kw):
    return sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.6, 0, -0.5],
                   caption="A weathered wooden crate.", **kw)


def ball(**kw):
    return sr.node("ball", sr.ellipsoid([0.4, 0.4, 0.4]), translate=[-1.0, 0.4, 0.6], caption="A red rubber ball.", **kw)


def lamp(**kw):
    return sr.node("lamp", sr.capsule([0, 0, 0], [0, 1.6, 0], 0.06), translate=[-1.8, 0, -1.2],
                   caption="A thin iron lamp post.", **kw)


def floor(size=(6, 6)):
    return sr.node("floor", sr.plane(size, axes=["x", "z"]), caption="Bare floorboards.")


def valid_scenes():
    out = []

    def add(name, note, scene):
        out.append({"name": name, "note": note, "scene": scene})

    # ---- one shape each ----
    add("box_crate", "box with anchor base, turned by an euler yaw; the docstring's own example",
        sr.scene(3, [crate(rotate=sr.euler(yaw=30))], [cam("main", [4, 1.6, 6], [0, 0.8, 0], fov=50)], id="yard"))
    add("points_named", "points shape with names: three survey pegs",
        sr.scene(3, [sr.node("pegs", sr.points([[-1.5, 0, -1], [1.5, 0, -1], [0, 0, 1.5]], names=["a", "b", "c"]))],
                 [front(fov=45)]))
    add("wire_cube", "wire shape: the twelve edges of a cube 2 units across",
        sr.scene(3, [sr.node("frame", sr.wire(CUBE, CUBE_EDGES), caption="A cube of thin steel rods.")],
                 [cam("main", [5, 4, 7], [0, 1, 0], fov=40, size=SQUARE)]))
    add("ellipsoid_lonlat", "ellipsoid with a lonlat surface chart (the only chart, given anyway)",
        sr.scene(3, [sr.node("globe", sr.ellipsoid([1.2, 1.0, 1.2], anchor="base"), caption="A painted globe.",
                             surface={"chart": "lonlat", "texture": {"kind": "map", "of": "earth"}})],
                 [cam("main", [0, 1.5, 7], [0, 1.0, 0], fov=40, size=SQUARE)]))
    add("capsule_post", "capsule shape: a lamp post, and a ball",
        sr.scene(3, [lamp(), ball()], [cam("main", [2, 1.8, 7], [-1, 0.8, 0], fov=45)]))
    add("plane_poster", "plane with a surface whose chart is omitted (a plane has exactly one chart)",
        sr.scene(3, [sr.node("poster", sr.plane([1.6, 2.2]), translate=[0, 1.4, -1],
                             caption="A circus poster on a board.", surface={"texture": "circus poster, faded red"})],
                 [cam("main", [0.5, 1.5, 6], [0, 1.4, -1], fov=40)]))
    add("box_face_surface", "box with surface {chart: face:+z}: a label on the crate's front face",
        sr.scene(3, [crate(surface={"chart": "face:+z", "texture": "FRAGILE stencil"})], [front()]))
    add("skeleton_body18_parts", "explicit skeleton with body-18 joint names and bones, with parts",
        sr.scene(3, [sr.node("keeper", sr.skeleton(STANDING, BONES), caption="An old lighthouse keeper.",
                             parts={"head": "A white beard, a scarlet wool cap.", "torso": "A navy jumper.",
                                    "l_hand": "A brass lantern.", "r_hand": "A bare hand."})],
                 [cam("main", [0.6, 1.2, 6], [0, 0.9, 0], fov=35)]))
    add("rig_standing", "the body18 rig standing, default stature, with a part",
        sr.scene(3, [sr.node("walker", sr.figure(), caption="A woman in a yellow raincoat.",
                             parts={"head": "Wet hair under a hood."})],
                 [cam("main", [0.5, 1.3, 6], [0, 0.9, 0], fov=35)]))
    add("rig_posed", "the body18 rig posed: right arm raised, left knee bent, head turned, torso leaning",
        sr.scene(3, [sr.node("waver", sr.figure(stature=1.7, pose={
            "r_shoulder": sr.planes([1, 0, 150]), "r_elbow": sr.planes([1, 0, 20]),
            "l_hip": sr.axis_angle([1, 0, 0], -40), "l_knee": sr.axis_angle([1, 0, 0], 70),
            "head": sr.euler(yaw=20), "torso": sr.euler(pitch=5)}, root=[0, 0, 0]), caption="A boy waving.")],
                 [cam("main", [1, 1.4, 6.5], [0, 1.0, 0], fov=35)]))
    add("rig_directions", "the body18 rig posed by DIRECTIONS: each segment told where to point (left arm out, forearm up, right thigh forward, leaning)",
        sr.scene(3, [sr.node("signaller", sr.figure(stature=1.8, pose={
            "l_shoulder": [1, 0, 0], "l_elbow": [0, 1, 0], "r_shoulder": [-0.3, -1, 0.2],
            "r_hip": [0, -1, 0.6], "r_knee": [0, -1, -0.2], "torso": [0, 1, 0.15]}),
                             caption="A signalman in an orange vest.", parts={"head": "A flat cap.", "l_hand": "A green flag."})],
                 [cam("main", [1.5, 1.5, 6.5], [0, 1.0, 0], fov=35)]))

    # ---- rotations ----
    add("rotation_planes", "planes rotation, two turns, axes given by name and by index",
        sr.scene(3, [crate(rotate=sr.planes(["z", "x", 25], [1, 2, 10]))], [front()]))
    add("rotation_axis_angle", "axis_angle rotation about a tilted axis",
        sr.scene(3, [crate(rotate=sr.axis_angle([0, 1, 0.2], 40))], [front()]))
    add("rotation_from_to", "from_to rotation: the post tipped from up toward +x",
        sr.scene(3, [lamp(rotate=sr.from_to([0, 1, 0], [0.5, 1, 0])), ball()], [front(fov=55)]))
    add("rotation_matrix", "matrix rotation: an exact quarter turn about y",
        sr.scene(3, [crate(rotate={"matrix": ROT_Y90})], [front()]))

    # ---- the tree and the world ----
    add("nested_three_deep", "nodes nested three deep (table > tray > cup > spoon), the tray turned, a group node "
                             "with no shape",
        sr.scene(3, [sr.node("table", sr.box([1.6, 0.75, 1.0], anchor="base"), caption="A kitchen table."),
                     sr.node("tray", sr.box([0.6, 0.03, 0.4], anchor="base"), parent="table", translate=[0.2, 0.75, 0],
                             rotate=sr.planes([2, 0, 15])),
                     sr.node("cup", sr.ellipsoid([0.05, 0.06, 0.05], anchor="base"), parent="tray",
                             translate=[0.1, 0.03, 0.05]),
                     sr.node("spoon", sr.capsule([0, 0, 0], [0.12, 0.02, 0], 0.008), parent="cup",
                             translate=[0.04, 0.1, 0]),
                     sr.node("set", None, translate=[-0.6, 0.75, 0.1]),
                     sr.node("plate", sr.ellipsoid([0.13, 0.01, 0.13], anchor="base"), parent="set")],
                 [cam("main", [1.5, 2.6, 5], [0, 0.75, 0], fov=40)], unit="m"))
    add("named_axes", "named axes (east, up, south) used by a plane rotation and a plane's axes",
        sr.scene(3, [sr.node("crate", sr.box([1.0, 0.8, 1.2], anchor="base"), translate=[0.6, 0, -0.5],
                             rotate=sr.planes(["south", "east", 20])),
                     sr.node("mat", sr.plane([3, 2], axes=["east", "south"]), translate=[0, 0.01, 0])],
                 [front()], axes=["east", "up", "south"]))
    add("z_up", "a z-up scene (up [0, 0, 1]): a crate standing on z = 0, rotated with planes (euler assumes y up), "
                "the camera's up inherited from the scene",
        sr.scene(3, [sr.node("crate", sr.box([1.0, 1.2, 0.8]), translate=[0.5, -0.5, 0.4], rotate=sr.planes([0, 1, 30])),
                     sr.node("pole", sr.capsule([0, 0, 0], [0, 0, 2], 0.05), translate=[-1.2, 0.8, 0])],
                 [cam("main", [6, -6, 3], [0, 0, 0.8], fov=45)], up=[0, 0, 1]))
    add("mirrored", "a mirrored node: scale [-1, 1, 1] (a negative scale is allowed), next to the plain one",
        sr.scene(3, [sr.node("left_glove", sr.wire([[0, 0, 0], [0.3, 0.1, 0], [0.25, 0.4, 0]], [[0, 1], [1, 2]]),
                             translate=[-0.8, 0.5, 0]),
                     sr.node("right_glove", sr.wire([[0, 0, 0], [0.3, 0.1, 0], [0.25, 0.4, 0]], [[0, 1], [1, 2]]),
                             translate=[0.8, 0.5, 0], scale=[-1, 1, 1])],
                 [cam("main", [0, 1, 6], [0, 0.7, 0], fov=35, size=SQUARE)]))
    add("uniform_scale", "a single-number scale: the crate at half size, and a doubled ball",
        sr.scene(3, [crate(scale=0.5), ball(scale=2)], [front()]))
    add("shared_entity", "two nodes sharing one entity: the same dog seen twice in a before / after scene",
        sr.scene(3, [sr.node("dog_before", sr.box([0.8, 0.6, 0.3], anchor="base"), translate=[-1.2, 0, 0], entity="rex",
                             caption="A wet sheepdog."),
                     sr.node("dog_after", sr.box([0.8, 0.6, 0.3], anchor="base"), translate=[1.2, 0, 0], entity="rex",
                             caption="A dry, fluffy sheepdog.", kind="character")],
                 [front()]))
    add("extra_members", "extra members at the scene and node level, kept untouched (open levels)",
        dict(sr.scene(3, [dict(crate(), note="seen from the gate", tags=["prop"])], [front()], id="kept"),
             source={"tool": "hand", "at": "1970-01-01"}))

    # ---- lenses ----
    add("lens_central_tour", "the central lenses: stereographic, equidistant (as 'fisheye', with max_theta_deg), "
                             "equisolid, sine; and the alias 'pinhole'",
        sr.scene(3, [crate(), ball(), lamp()],
                 [cam("stereo", [3, 1.8, 6], lens="stereographic", fov=100),
                  cam("fish", [3, 1.8, 6], lens={"type": "fisheye", "max_theta_deg": 80}, fov=150, size=SQUARE),
                  cam("solid", [3, 1.8, 6], lens="equisolid", fov=110, size=SQUARE),
                  cam("sine", [3, 1.8, 6], lens="sine", fov=120, size=SQUARE),
                  cam("pin", [3, 1.8, 6], lens="pinhole", fov=55)]))
    add("lens_ucm", "ucm lens with xi 0.5 (between pinhole and stereographic)",
        sr.scene(3, [crate(), ball(), lamp()], [cam("main", [3, 1.8, 6], lens={"type": "ucm", "xi": 0.5}, fov=110)]))
    add("lens_panoramic", "the panoramic lenses: cylindrical, equirectangular, mercator",
        sr.scene(3, [crate(), ball(), lamp()],
                 [cam("cyl", [0, 1.5, 6], lens="cylindrical", fov=120, size=SQUARE),
                  cam("equi", [0, 1.5, 6], lens="equirectangular", fov=180, size=SQUARE),
                  cam("merc", [0, 1.5, 6], lens="mercator", fov=120, size=SQUARE)]))
    add("lens_panini", "panini lens with d 1 (the classic Pannini), a wide view",
        sr.scene(3, [crate(), ball(), lamp()], [cam("main", [0, 1.5, 6], lens={"type": "panini", "d": 1.0}, fov=140)]))
    add("lens_isometric", "an orthographic isometric view: eye along (1, 1, 1), f in pixels per world unit",
        sr.scene(3, [crate(), ball(), lamp()], [cam("iso", [5, 5, 5], [0, 0.5, 0], lens="orthographic", f=120,
                                                    size=SQUARE)]))
    add("lens_oblique", "an oblique (cabinet-like) view: orthographic named 'oblique' with a shear",
        sr.scene(3, [crate(), ball(), lamp()], [cam("cab", [0, 0.8, 8], lens={"type": "oblique", "shear": [0.35, -0.35]},
                                                    f=110, size=SQUARE)]))
    add("off_centre", "an off-centre center: the optical axis meets the picture left of and below the middle "
                      "(a shifted lens)",
        sr.scene(3, [crate(), ball()], [cam("shift", [2, 1.5, 7], [0, 0.6, 0], fov=50, center=[340, 720])]))

    # ---- other dimensions ----
    add("flat_2d", "a 2D scene with a 2D camera: its picture is 1D, so it has no image (f given)",
        sr.scene(2, [sr.node("hut", sr.box([2, 1.5], anchor="base"), translate=[0, 0]),
                     sr.node("tree", sr.capsule([0, 0], [0, 2.5], 0.2), translate=[2.2, 0]),
                     sr.node("stones", sr.points([[-2, 0.1], [-1.6, 0.05], [-2.4, 0.08]]))],
                 [sr.camera("eye", [0.0, 7.0], [0.0, 0.8], f=300)]))
    add("tesseract_4d", "a 4D tesseract (box with 4 sizes, turned in the x-w and y-w planes) through a chain: a 4D "
                        "camera (3D picture, no image) and then a 3D camera with an image",
        sr.scene(4, [sr.node("tess", sr.box([2, 2, 2, 2]), rotate=sr.planes([0, 3, 30], ["y", "w", 20]),
                             caption="A glass tesseract.")],
                 [sr.camera("c4", [0, 0, 0, -6], [0, 0, 0, 0], f=6),
                  cam("c3", [3, -2.5, 6], [0, 0, 0], up=[0, -1, 0], dim=3, fov=40, size=SQUARE)],
                 [sr.chain("tess_view", ["c4", "c3"])]))
    cloud = [[round(2.4 * ((i * 7 + k * 3) % 11 / 10.0 - 0.5), 3) for k in range(5)] for i in range(12)]
    add("cloud_5d", "a 5D point cloud through an orthographic camera that keeps k = 2 axes, with an image",
        sr.scene(5, [sr.node("cloud", sr.points(cloud), caption="Twelve samples.")],
                 [cam("pca", [4, 3, 5, 2, 1], [0, 0, 0, 0, 0], lens={"type": "orthographic", "k": 2}, f=150,
                      size=SQUARE)]))

    # ---- compound views ----
    add("composite_two_groups", "a composite with two groups: one 'direct' (the master turned to face it), one "
                                "through its own low camera with size 'master'",
        sr.scene(3, [crate(), ball(), lamp()],
                 [cam("master", [3, 2.5, 7], [0, 0.6, 0], fov=50), cam("low", [-1, 0.2, 6], [-1, 0.4, 0.6], fov=40)],
                 [sr.composite("mixed", "master", [sr.group(["crate"], "direct"),
                                                   sr.group(["ball"], "low", size="master")])]))
    add("composite_anchor_none", "a composite whose group has anchor 'none' (lands where its camera puts it), an "
                                 "anchor point 'at', and an explicit back-to-front order",
        sr.scene(3, [crate(), ball(), lamp()],
                 [cam("master", [3, 2.5, 7], [0, 0.6, 0], fov=50), cam("side", [7, 1.5, 0], [0, 0.6, 0], fov=45)],
                 [sr.composite("free", "master", [sr.group(["lamp"], "side", anchor="none", at=[-1.8, 0.8, -1.2])],
                               order=["lamp", "crate", "ball"])]))
    add("regions_halves", "a regions view: one camera over the top half of the page, another over the bottom half",
        sr.scene(3, [crate(), ball(), lamp()],
                 [cam("high", [0, 6, 6], [0, 0.5, 0], fov=50), cam("level", [0, 1, 7], [0, 0.8, 0], fov=50)],
                 [sr.regions("split", [("high", [[0, 0], [832, 0], [832, 608], [0, 608]]),
                                       ("level", [[0, 608], [832, 608], [832, 1216], [0, 1216]])])]))
    add("room", "a room: floor plane, two wall planes, a box table, a rig figure; three cameras: outside (through "
                "the open front), at the threshold, inside (wide)",
        sr.scene(3, [floor(),
                     sr.node("back_wall", sr.plane([6, 3]), translate=[0, 1.5, -3], caption="Whitewashed plaster.",
                             surface={"chart": "plane", "texture": "plaster"}),
                     sr.node("left_wall", sr.plane([6, 3], axes=["z", "y"]), translate=[-3, 1.5, 0],
                             caption="Blue tiles."),
                     sr.node("table", sr.box([1.2, 0.75, 0.8], anchor="base"), translate=[0.6, 0, -1.0],
                             caption="A pine table."),
                     sr.node("cook", sr.figure(stature=1.68), translate=[-0.8, 0, -0.4], rotate=sr.euler(yaw=30),
                             caption="A cook in a white apron.")],
                 [cam("outside", [0.5, 1.7, 11], [0, 1.0, -1], fov=40),
                  cam("threshold", [0.3, 1.6, 4.5], [0, 0.9, -1], fov=60),
                  cam("inside", [2.6, 1.6, 2.6], [-1.2, 0.8, -1.2], fov=80, size=SQUARE)], id="kitchen", unit="m"))
    return out


def _find(scenes, name):
    return next(s for s in scenes if s["name"] == name)


def broken_cases(scenes):
    out = []

    def case(name, code, frm, mutate):
        sc = copy.deepcopy(_find(scenes, frm)["scene"])
        mutate(sc)
        out.append({"name": name, "code": code, "from": frm, "scene": sc})

    def node(sc, nid):
        return next(n for n in sc["nodes"] if n.get("id") == nid)

    def camera(sc, cid):
        return next(c for c in sc["cameras"] if c.get("id") == cid)

    def view(sc, vid):
        return next(v for v in sc["views"] if v.get("id") == vid)

    def setin(d, path, value):
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value

    # ---- the scene ----
    case("schema_wrong", "schema", "box_crate", lambda s: s.update(schema="crane-scene/2"))
    case("dim_float", "dim", "points_named", lambda s: s.update(dim=3.0))
    case("axes_repeated", "axes", "named_axes", lambda s: s.update(axes=["east", "east", "south"]))
    case("up_zero", "up", "z_up", lambda s: s.update(up=[0, 0, 0]))
    case("cameras_not_a_list", "list", "box_crate", lambda s: s.update(cameras={"main": s["cameras"][0]}))
    case("node_not_an_object", "list", "points_named", lambda s: s["nodes"].append("pegs2"))
    case("scene_near_miss_cameraz", "unknown_key", "box_crate", lambda s: s.update(cameraz=[]))
    case("node_near_miss_transfrom", "unknown_key", "box_crate",
         lambda s: node(s, "crate").update(transfrom=node(s, "crate").pop("transform")))
    case("transform_unknown_key", "unknown_key", "uniform_scale",
         lambda s: node(s, "crate")["transform"].update(translat=[0, 0, 0]))
    case("camera_unknown_key", "unknown_key", "box_crate", lambda s: camera(s, "main").update(focal=900))
    case("caption_not_a_string", "field_type", "box_crate", lambda s: node(s, "crate").update(caption=5))
    # ---- nodes ----
    case("node_id_missing", "node_id", "capsule_post", lambda s: node(s, "ball").pop("id"))
    case("node_id_twice", "node_duplicate", "capsule_post", lambda s: node(s, "ball").update(id="lamp"))
    case("node_parent_unknown", "node_parent", "nested_three_deep", lambda s: node(s, "cup").update(parent="saucer"))
    case("node_parent_loop", "node_cycle", "nested_three_deep", lambda s: node(s, "table").update(parent="spoon"))
    case("translate_two_numbers", "vector", "box_crate",
         lambda s: node(s, "crate")["transform"].update(translate=[0.6, 0]))
    case("scale_zero", "scale", "mirrored", lambda s: node(s, "right_glove")["transform"].update(scale=[0, 1, 1]))
    # ---- rotations ----
    case("rotation_two_forms", "rotation_form", "rotation_planes",
         lambda s: node(s, "crate")["transform"]["rotate"].update(euler={"yaw": 10}))
    case("rotation_plane_not_a_triple", "rotation_form", "rotation_planes",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "planes", 1], [1, 2]))
    case("rotation_axis_same", "rotation_axis", "rotation_planes",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "planes", 0], ["x", "x", 25]))
    case("rotation_axis_unknown_name", "rotation_axis", "named_axes",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "planes", 0], ["north", "east", 20]))
    case("euler_in_4d", "rotation_3d_only", "tesseract_4d",
         lambda s: node(s, "tess")["transform"].update(rotate=sr.euler(yaw=10)))
    case("euler_in_z_up", "rotation_3d_only", "z_up",
         lambda s: node(s, "crate")["transform"].update(rotate=sr.euler(yaw=30)))
    case("rotation_matrix_mirror", "rotation_matrix", "rotation_matrix",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "matrix"], [[0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    case("rotation_matrix_not_orthonormal", "rotation_matrix", "rotation_matrix",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "matrix"], [[0, 0, 1], [0, 1.1, 0], [-1, 0, 0]]))
    case("axis_angle_zero_axis", "rotation_zero", "rotation_axis_angle",
         lambda s: setin(node(s, "crate"), ["transform", "rotate", "axis_angle", "axis"], [0, 0, 0]))
    case("from_to_opposite", "rotation_opposite", "rotation_from_to",
         lambda s: setin(node(s, "lamp"), ["transform", "rotate", "from_to", "to"], [0, -2, 0]))
    # ---- shapes ----
    case("shape_type_cube", "shape_type", "box_crate", lambda s: node(s, "crate")["shape"].update(type="cube"))
    case("box_size_negative", "shape_size", "box_crate", lambda s: node(s, "crate")["shape"].update(size=[1, -0.8, 1.2]))
    case("names_one_short", "shape_points", "points_named", lambda s: node(s, "pegs")["shape"]["names"].pop())
    case("wire_edge_to_itself", "shape_edge", "wire_cube", lambda s: node(s, "frame")["shape"]["edges"].append([3, 3]))
    case("bone_unknown_joint", "shape_edge", "skeleton_body18_parts",
         lambda s: node(s, "keeper")["shape"]["bones"].append(["neck", "tail"]))
    case("anchor_bottom", "shape_anchor", "box_crate", lambda s: node(s, "crate")["shape"].update(anchor="bottom"))
    case("plane_axes_same", "shape_axes", "room", lambda s: node(s, "floor")["shape"].update(axes=["x", "x"]))
    case("bone_zero_length", "bone_length", "skeleton_body18_parts",
         lambda s: node(s, "keeper")["shape"]["joints"].update(r_wrist=list(STANDING["r_elbow"])))
    case("rig_unknown", "rig", "rig_standing", lambda s: node(s, "walker")["shape"].update(rig="body25"))
    case("rig_in_4d", "rig_3d_only", "tesseract_4d", lambda s: s["nodes"].append(sr.node("walker", sr.figure())))
    case("rig_pose_wrist", "rig_joint", "rig_posed",
         lambda s: node(s, "waver")["shape"]["pose"].update(r_wrist=sr.planes([0, 1, 10])))
    case("rig_proportion_unknown", "rig_proportion", "rig_posed",
         lambda s: node(s, "waver")["shape"].update(proportions={"upper_arm": 0.9, "wrist": 1.1}))
    case("rig_proportion_not_positive", "rig_proportion", "rig_posed",
         lambda s: node(s, "waver")["shape"].update(proportions={"thigh": 0}))
    case("rig_pose_zero_direction", "rotation_zero", "rig_directions",
         lambda s: node(s, "signaller")["shape"]["pose"].update(l_elbow=[0, 0, 0]))
    case("rig_pose_short_direction", "vector", "rig_directions",
         lambda s: node(s, "signaller")["shape"]["pose"].update(l_elbow=[0, 1]))
    case("skeleton_joints_and_rig", "skeleton_form", "skeleton_body18_parts",
         lambda s: node(s, "keeper")["shape"].update(rig="body18"))
    case("part_tail", "parts", "rig_standing", lambda s: node(s, "walker")["parts"].update(tail="A fox's tail."))
    case("parts_on_a_box", "parts", "box_crate", lambda s: node(s, "crate").update(parts={"head": "A lid."}))
    case("surface_chart_unknown_face", "surface_chart", "box_face_surface",
         lambda s: node(s, "crate")["surface"].update(chart="face:+q"))
    case("surface_on_capsule", "surface_chart", "capsule_post", lambda s: node(s, "lamp").update(surface={}))
    # ---- cameras ----
    case("camera_id_empty", "camera_id", "box_crate", lambda s: camera(s, "main").update(id=""))
    case("view_id_missing", "view_id", "tesseract_4d", lambda s: view(s, "tess_view").pop("id"))
    case("view_id_is_a_camera_id", "id_duplicate", "composite_two_groups", lambda s: view(s, "mixed").update(id="low"))
    case("camera_dim_too_big", "camera_dim", "box_crate", lambda s: camera(s, "main").update(dim=4))
    case("pose_without_target", "camera_pose", "box_crate", lambda s: camera(s, "main")["pose"].pop("target"))
    case("looking_along_up", "camera_degenerate", "box_crate",
         lambda s: camera(s, "main")["pose"].update(eye=[0, 8, 0], target=[0, 0, 0]))
    case("eye_is_target", "camera_degenerate", "box_crate",
         lambda s: camera(s, "main")["pose"].update(eye=[0, 0.8, 0]))
    case("camera_matrix_mirror", "camera_matrix", "box_crate",
         lambda s: camera(s, "main").update(pose={"eye": [0, 0.8, 7], "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]][:2] + [[0, 0, -1]]}))
    case("lens_misspelt", "lens_unknown", "box_crate", lambda s: camera(s, "main").update(lens="fishey"))
    case("ucm_xi_negative", "lens_param", "lens_ucm", lambda s: camera(s, "main")["lens"].update(xi=-0.5))
    case("k_too_big", "lens_param", "cloud_5d", lambda s: camera(s, "pca")["lens"].update(k=5))
    case("max_theta_past_reach", "lens_param", "lens_central_tour",
         lambda s: camera(s, "fish")["lens"].update(max_theta_deg=200))
    case("panoramic_in_2d", "lens_dim", "flat_2d", lambda s: camera(s, "eye").update(lens="cylindrical"))
    case("f_and_fov", "camera_scale", "box_crate", lambda s: camera(s, "main").update(f=900))
    case("fov_past_pinhole_reach", "camera_scale", "box_crate", lambda s: camera(s, "main").update(fov=190))
    case("image_on_a_3d_picture", "image", "tesseract_4d",
         lambda s: camera(s, "c4").update(image={"w": 1024, "h": 1024}))
    case("image_width_zero", "image", "box_crate", lambda s: camera(s, "main")["image"].update(w=0))
    case("center_three_numbers", "center", "off_centre", lambda s: camera(s, "shift").update(center=[340, 720, 0]))
    # ---- views ----
    case("view_type_misspelt", "view_type", "tesseract_4d", lambda s: view(s, "tess_view").update(type="chains"))
    case("master_unknown", "view_camera", "composite_two_groups", lambda s: view(s, "mixed").update(master="nobody"))
    case("direct_in_a_chain", "view_camera", "tesseract_4d", lambda s: view(s, "tess_view")["cameras"].append("direct"))
    case("chain_reversed", "chain_dim", "tesseract_4d", lambda s: view(s, "tess_view")["cameras"].reverse())
    case("group_node_unknown", "view_node", "composite_two_groups",
         lambda s: view(s, "mixed")["groups"][1]["nodes"].append("ghost"))
    case("node_in_two_groups", "view_node_twice", "composite_two_groups",
         lambda s: view(s, "mixed")["groups"][1]["nodes"].append("crate"))
    case("group_anchor_centre", "group_option", "composite_anchor_none",
         lambda s: view(s, "free")["groups"][0].update(anchor="centre"))
    case("region_not_convex", "region_polygon", "regions_halves",
         lambda s: view(s, "split")["regions"][1].update(polygon=[[0, 608], [832, 608], [416, 800], [832, 1216],
                                                                  [0, 1216]]))

    def three(s):
        node(s, "lamp")["transform"]["translate"] = [-1.8, 0]
        camera(s, "low")["lens"] = "fishey"
        view(s, "mixed")["groups"][0]["anchor"] = "centre"
    sc = copy.deepcopy(_find(scenes, "composite_two_groups")["scene"])
    three(sc)
    out.append({"name": "three_at_once", "codes": ["vector", "lens_unknown", "group_option"],
                "from": "composite_two_groups", "scene": sc})
    return out


def build_valid():
    return {"_comment": "GENERATED by make_fixtures.py with priv/geometry/scene_record.py's "
                        "builders; do not edit by hand.", "scenes": valid_scenes()}


def build_broken():
    return {"_comment": "GENERATED by make_fixtures.py: each case is the valid scene `from` "
                        "(valid.json) with ONE thing broken; do not edit by hand.",
            "cases": broken_cases(valid_scenes())}


def _write(name, data):
    with open(os.path.join(HERE, name), "w") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print("wrote", os.path.join(HERE, name))


if __name__ == "__main__":
    _write("valid.json", build_valid())
    _write("broken.json", build_broken())
