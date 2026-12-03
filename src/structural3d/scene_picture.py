"""scene_picture: ONE picture -> ONE crane-scene/1 (its camera, its ground, its posed figures), so that
the same scene can be drawn again from another camera (scene_project / scene_layout), measured, or
given a body (scene_solid, scene_mesh).

This module reads nothing from a picture itself. It takes the EVIDENCE other tools read from it and
puts it together; each kind of evidence is optional and each step says what it rested on:

    evidence                         read by (not here)                          used for
    people: 2D body-18 joints        OpenPose (scene_lift.read_openpose)         the figures
    points: (H, W, 3) point map      MoGe-2 through ComfyUI (metric, camera frame) camera, ground, depth of every joint
    nearness: (H, W) relative depth  Depth-Anything-V2 Small (larger = nearer)    which way limbs tilt (weaker)
    segments: [[x0, y0, x1, y1]]     a line detector (OpenCV LSD)                 camera, when there is no point map

    from structural3d import scene_picture as spi, scene_lift as lift, scene_layout as sl, scene_project as sp
    from structural3d import scene_solid as ss, scene_mesh as sm

    people = lift.read_openpose(pose_json, w, h)
    got = spi.scene_from_picture((w, h), people, points=points)          # or nearness=..., segments=...
    got["scene"]                       # crane-scene/1: camera "picture", node "ground" (kind mask), "figure", ...
    got["camera"]["source"], got["camera"]["pitch_deg"], got["camera"]["fov"], got["camera"]["reliable"]
    got["figures"][0]["residual"]["mean_off_heads"], got["figures"][0]["ambiguous"]
    got["cautions"], got["assumed"]    # read these: every weak step is a plain sentence here
    again = spi.other_reading(got)     # the same picture with every ambiguous limb read the other way
    cam2 = sl.camera_around("side", got["scene"], ["figure"], yaw=90, pitch=5)        # a new viewpoint
    record, info = sp.project(sl.with_camera(got["scene"], cam2), "side")            # ... as a MOSS layout
    J, cam = spi.joints(got), spi.camera(got)       # world joints and the nd.Camera: what the body modules take
    mesh = sm.mesh_of(ss.figure_solids(J))          # ... then sm.bake(mesh, picture, cam), sm.to_glb(...)

scene_from_picture(size, people, points=None, nearness=None, segments=None, fov=None, camera=None,
                   id="picture", stature=None, proportions="fit", balance=True, node_ids=None) -> got
    size      (w, h) of the picture, pixels.
    node_ids  optional: one node id per entry of `people` (default "figure", "figure2", ...); scene_people uses it.
    people    what scene_lift.read_openpose returns: [{"keypoints": {joint: [x, y]}, "confidence"?}, ...]
              (or one such dict). A person without neck, a shoulder and a hip is skipped and listed
              in got["skipped"] with the reason; nobody is dropped silently.
    points    (H, W, 3) camera-frame points (x right, y DOWN, z forward), nan/inf where invalid. Gives
              the camera (focal length, pitch, roll, height), the ground plane, and a metric depth at
              every joint. A y-up map (glTF, OpenGL) is refused with a message saying so. The map may
              be smaller than the picture as long as it COVERS it (map pixel (i, j) is the picture
              point ((i + 0.5) w / W, (j + 0.5) h / H)): average blocks to shrink one; plain slicing
              points[::2, ::2] shifts every pixel by half a pixel and the camera comes back cautioned.
    nearness  (H, W) relative depth, LARGER = NEARER, any gain and offset. Used only for the joints'
              depth, and only when there is no point map. A map that is the other way round (a depth
              map) is not refused, because nothing in one map says which it is. The fit checks whether
              the reverse reading explains the figure FAR better and then says so in got["cautions"]
              (figures[i]["depth"]["inverted_suspected"]); it catches the clear cases only (about one
              reversed map in five), so check the map's sense yourself: a nearer thing must be larger.
    segments  straight line segments of the picture. Used for the camera when there is no point map
              (figure pixels are left out first), and as a CROSS-CHECK of the point map's camera when
              there is one (got["camera"]["agreement"]).
    fov       the picture's horizontal field of view in degrees, when it is KNOWN (it then replaces
              the measured one). camera: a ready crane-scene/1 camera record to use as is: its world
              is then the scene's world. With `points` as well, the ground is measured in the map and
              used when it is level in that world (within 5 degrees of its up; a caution otherwise);
              without, the ground is put under the first figure's feet.
    Each fit in got["figures"] keeps its OWN scene (the figure in the camera's world as fitted);
    got["scene"] holds copies, moved onto the ground where the ground is the feet's level.
    stature, proportions: passed to scene_fit.figure_from_picture for every figure.
    balance   only when the camera has to be ASSUMED (no point map, no usable lines): a level camera
              reads a picture taken from above as a figure leaning toward it. With balance=True the
              first figure is fitted once with a level camera; if it STANDS (its pelvis is at least
              0.7 of a leg above its lower ankle) and its weight is not over its feet by 2 to 35
              degrees toward or away from the camera, the camera is pitched by that angle and the
              figures are fitted again. It is an assumption (a standing body's weight is over its
              feet), named in got["assumed"], and wrong for a figure caught mid-stride or leaning
              on something. The assumed field of view is 50 degrees across the picture's LONGER
              side (about a 40 mm lens), not across its width: a portrait picture is not a wide shot.

    got = {
      "scene":   a valid crane-scene/1 scene: camera id "picture"; a node "ground" (a plane at y = 0,
                 kind "mask": kept as structure, never asked of a renderer) when a ground is known or
                 assumed; one node per figure ("figure", "figure2", ...), each on the ground.
      "camera":  {"source": "points" | "lines" | "given" | "assumed", "record": the camera record,
                 "fov", "f", "pitch_deg", "roll_deg" (None for a given camera), "height" (None unless
                 measured), "reliable": bool,
                 "cautions": [...], "agreement": None | scene_camera.compare(points camera, lines camera),
                 "segments_used": None | [n outside the figures' boxes (what the lines camera was fitted
                 from), n given]}
      "ground":  {"source": "points" | "feet" | None, "y": 0.0, ...scene_camera's ground report when measured}
                 "feet": no ground was measured; the level plane under the first figure's lower ankle.
      "figures": [scene_fit fit, ...] in the order of `people` (skipped ones left out).
      "skipped": [{"index": i, "why": str}],
      "evidence": {"points": bool, "nearness": bool, "segments": n, "people": n},
      "cautions": [str], "assumed": [str]: everything weak or assumed, camera and ground first.
      "reusable": what each part of this result is on its own (the camera for "what shot made this
                 picture", the figure for a layout from another side, the solids for a depth map or
                 a mesh): {name: {"what", "use"}}. Documentation carried with the data.
    }

other_reading(got) -> the same result with every figure replaced by its fit["pair"][1] (each
    AMBIGUOUS segment read the other way); the scene's nodes are replaced to match. When nothing is
    ambiguous the result equals `got`. The picture cannot tell these two apart; a second view, a
    person, or a better depth map can. The other reading is a fit of its own: its "ambiguous" list
    is scored on ITS figure and need not be the same list (a flipped upper arm moves the forearm).

joints(got, node=None) -> {joint: [x, y, z]}: a fitted figure's 18 joints in the scene's world
    (default: the first figure). This is what scene_solid.figure_solids takes.
camera(got) -> the picture's camera as an nd.Camera (what scene_solid.pointmap and scene_mesh.bake
    take; `got["camera"]["record"]` is the same camera as a crane-scene/1 record).

turnaround(got, yaws=(0, 90, 180, 270), pitch=5.0, node=None, size=None) -> [(camera record, record, info), ...]
    The recovered figure (default: the first) drawn from each yaw around it (0 = in front of it), as
    crane-element/1 records ready for a MOSS layout: scene_layout.camera_around + scene_project.project.
    The ground node is left out of these records (other figures and things stay in).

Limits, plainly. One picture: what it does not show is not recovered (the back of a figure, a hidden
limb: read fit["ambiguous"] and fit["depth"]["hidden"]). Objects other than people are not fitted.
Several people are fitted one by one; they do not hide one another in the depth reasoning. With no
point map the ground's height and the camera's distance are conventions, not measurements, and say so.
"""

import copy
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_record as sr      # noqa: E402
from . import scene_project as sp     # noqa: E402
from . import scene_fit as sf         # noqa: E402
from . import scene_lines as slines   # noqa: E402
from . import scene_camera as scam    # noqa: E402
from . import scene_layout as sla     # noqa: E402

__all__ = ["scene_from_picture", "other_reading", "turnaround", "joints", "camera", "GROUND_SIZE"]

#: the side of the square ground patch written into the scene (scene units), centred under the figures
GROUND_SIZE = 6.0
#: balance: a figure "stands" when its pelvis is this share of a leg above its lower ankle; a lean
#: between these bounds (degrees) is read as the camera's pitch
STANDS = 0.7
BALANCE_MIN, BALANCE_MAX = 2.0, 35.0
#: with a GIVEN camera, a measured ground counts as that camera's world's ground when its normal is within this of world up
GIVEN_LEVEL_DEG = 5.0
#: margins (pixels) of the box around a figure's joints that is left out of the ground and line searches
_BOX_PAD = (20.0, 40.0, 20.0, 12.0)        # left, top, right, bottom

_REUSABLE = {
    "camera": {"what": "the pinhole camera that took the picture: focal length / field of view, pitch, roll, and "
                       "(with a point map) its height over the ground",
               "use": "on its own: 'what shot made this reference' (lens and angle to repeat it); put it in any "
                      "crane-scene/1 scene's cameras to draw new things INTO the same picture"},
    "ground": {"what": "the level plane the picture stands on, y = 0 in the scene's world",
               "use": "stand other nodes on it; cast shadows or contact; the reference for 'how high is the camera'"},
    "figures": {"what": "each person as the body18 rig: pose, build (proportions), stature, with both readings "
                        "of every limb the picture leaves open",
                "use": "scene_layout / scene_project from another side (a turnaround, a new panel); "
                       "scene_layout.adherence as the plan a render is scored against; a body: "
                       "scene_solid.figure_solids(scene_picture.joints(got)) for a depth or normal conditioning map "
                       "(scene_solid.pointmap(solids, scene_picture.camera(got))), then scene_mesh.mesh_of / bake / "
                       "to_glb / to_stl / to_obj"},
    "scene": {"what": "all of it as one crane-scene/1 record",
              "use": "anything that reads the record: scene_project.project, to_svg, diagnose, another camera"},
}


def _people(people):
    if isinstance(people, dict):
        people = [people]
    if not isinstance(people, (list, tuple)):
        raise ValueError("scene_from_picture: people must be scene_lift.read_openpose's list (or one of its entries)")
    out = []
    for i, p in enumerate(people):
        if not isinstance(p, dict) or not isinstance(p.get("keypoints"), dict):
            raise ValueError(f"scene_from_picture: people[{i}] must be {{'keypoints': {{joint: [x, y]}}, 'confidence'?}}")
        # a joint given as None (or with a non-finite coordinate) is a joint that was not found
        kp = {}
        for k, v in p["keypoints"].items():
            try:
                if v is not None and len(v) == 2 and all(math.isfinite(float(c)) for c in v):
                    kp[k] = [float(v[0]), float(v[1])]
            except (TypeError, ValueError):
                pass
        out.append(dict(p, keypoints=kp))
    return out


def _box(kp):
    xs, ys = [float(v[0]) for v in kp.values()], [float(v[1]) for v in kp.values()]
    return [min(xs) - _BOX_PAD[0], min(ys) - _BOX_PAD[1], max(xs) + _BOX_PAD[2], max(ys) + _BOX_PAD[3]]


def _outside(segments, boxes):
    keep = []
    for s in segments:
        mx, my = (s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0
        if not any(b[0] <= mx <= b[2] and b[1] <= my <= b[3] for b in boxes):
            keep.append([float(v) for v in s])
    return keep


def _lines_camera(segments, boxes, size, fov):
    segs = _outside(segments, boxes)
    try:
        cam = slines.camera_from_segments(segs, size, fov_hint=fov)
    except ValueError as e:
        return None, f"no camera from the picture's lines ({len(segs)} of {len(segments)} segments lie outside the figures): {e}"
    cam["segments_used"] = [len(segs), len(segments)]
    return cam, None


def _renamed(rec, cid):
    r = copy.deepcopy(rec)
    r["id"] = cid
    return r


def _assumed_fov(w, h):
    """Horizontal field of view (degrees) of the assumed camera: scene_fit's rule (50 across the longer side)."""
    return sf.assumed_fov((w, h))


def _lean(fit):
    """(degrees the first figure's weight is off its feet TOWARD the camera, whether it stands)."""
    J = sf._record_joints(fit["scene"], fit["node"]["id"])
    cam = sp.build_camera(fit["camera"], fit["scene"])
    ank = [J[k] for k in ("l_ankle", "r_ankle") if k in fit["used"]]
    hips = [J[k] for k in ("l_hip", "r_hip")]
    if not ank:
        return 0.0, False
    feet = np.mean(ank, axis=0)
    pelvis = np.mean(hips, axis=0)
    weight = 0.5 * pelvis + 0.35 * J["neck"] + 0.15 * J["nose"]
    b = weight - feet
    fwd = np.array(cam.forward, dtype=float)
    fh = fwd - fwd[1] * np.array([0.0, 1.0, 0.0])
    n = np.linalg.norm(fh)
    if n < 1e-9 or b[1] <= 0:
        return 0.0, False
    toward = -float(b @ (fh / n))
    leg = fit["stature"] * (0.245 * fit["proportions"]["thigh"] + 0.246 * fit["proportions"]["shin"])
    stands = (pelvis[1] - min(a[1] for a in ank)) >= STANDS * leg
    return math.degrees(math.atan2(toward, float(b[1]))), bool(stands)


def scene_from_picture(size, people, points=None, nearness=None, segments=None, fov=None, camera=None,
                       id="picture", stature=None, proportions="fit", balance=True, node_ids=None):
    """Put a picture's evidence together into one scene. See the module docstring."""
    w, h = int(size[0]), int(size[1])
    if not (w > 0 and h > 0):
        raise ValueError(f"scene_from_picture: size must be (w, h) in pixels, got {size!r}")
    ppl = _people(people)
    usable, skipped = [], []
    for i, p in enumerate(ppl):
        kp = p["keypoints"]
        need = ("neck",)
        miss = [k for k in need if k not in kp]
        if not any(k in kp for k in ("l_shoulder", "r_shoulder")):
            miss.append("a shoulder")
        if not any(k in kp for k in ("l_hip", "r_hip")):
            miss.append("a hip")
        if miss:
            skipped.append({"index": i, "why": "no figure can be fitted without " + ", ".join(miss)})
        else:
            usable.append((i, p))
    boxes = [_box(p["keypoints"]) for _, p in usable]
    cautions, assumed = [], []
    P = None
    if points is not None:
        P = np.asarray(points, dtype=float)
        if P.ndim != 3 or P.shape[2] != 3:
            raise ValueError(f"scene_from_picture: points must be (H, W, 3), got shape {P.shape}")
    cam_out = {"source": None, "record": None, "fov": None, "f": None, "pitch_deg": None, "roll_deg": None,
               "height": None, "reliable": False, "cautions": [], "agreement": None, "segments_used": None}
    ground = {"source": None, "y": 0.0}
    ground_y = None
    lines_cam = None
    if segments is not None and len(segments):
        lines_cam, why = _lines_camera(segments, boxes, (w, h), fov)
        if why:
            cautions.append(why)
    if lines_cam is not None:
        cam_out["segments_used"] = lines_cam["segments_used"]
    if camera is not None:
        rec = _renamed(camera, "picture")
        c = sp.build_camera(rec, {"dim": 3})
        cam_out.update(source="given", record=rec, f=float(c.f), reliable=True,
                       fov=float(2 * math.degrees(math.atan(w / (2 * float(c.f))))),
                       pitch_deg=float(math.degrees(math.asin(float(np.clip(-c.forward[1], -1, 1))))))
        assumed.append("camera: the record given, used as is")
        if P is not None:
            g = scam.ground_from_points(P, exclude=boxes or None, size=(w, h))
            if g["found"]:
                up = c.R.T @ np.asarray(g["normal"], dtype=float)          # the ground's normal in the camera's world
                pt = np.asarray(c.c, dtype=float) + c.R.T @ np.asarray(g["point"], dtype=float)
                tilt = math.degrees(math.acos(float(np.clip(up[1], -1.0, 1.0))))
                if tilt <= GIVEN_LEVEL_DEG:
                    ground = dict(g, source="points", y=float(pt[1]), tilt_deg=tilt)
                    ground_y = float(pt[1])
                    cam_out["height"] = float(g["height"])
                else:
                    cautions.append(f"the ground measured in the point map is tilted {tilt:.1f} degrees against the given "
                                    f"camera's world (its y is not the ground's up): the ground is put under the first "
                                    f"figure's feet instead")
    elif P is not None:
        got = scam.camera_from_points(P, (w, h), exclude=boxes or None, fov=fov, id="picture")
        cam_out.update(source="points", record=got["camera"], fov=got["fov"], f=got["f"], pitch_deg=got["pitch_deg"],
                       roll_deg=got["roll_deg"], height=got["height"] if got["ground"]["found"] else None,
                       reliable=bool(got["reliable"]), cautions=list(got["cautions"]))
        assumed += list(got["assumed"])
        if got["ground"]["found"]:
            ground = dict(got["ground"], source="points", y=0.0)
            ground_y = 0.0
        else:
            cautions.append("no ground found in the point map: the camera is LEVEL by assumption and the ground is put "
                            "under the first figure's feet")
        if lines_cam is not None:
            cam_out["agreement"] = scam.compare(got, lines_cam)
            if lines_cam["reliable"] and not cam_out["agreement"]["agree"]:
                cautions.append("the camera from the point map and the camera from the picture's lines disagree: "
                                + "; ".join(cam_out["agreement"]["notes"]))
    elif lines_cam is not None and lines_cam["reliable"]:
        cam_out.update(source="lines", record=_renamed(lines_cam["camera"], "picture"), fov=lines_cam["fov"],
                       f=lines_cam["f"], pitch_deg=lines_cam["pitch_deg"], roll_deg=lines_cam["roll_deg"],
                       reliable=True, cautions=list(lines_cam["cautions"]))
        assumed += list(lines_cam["assumed"])
    else:
        if lines_cam is not None:
            cautions.append("the camera from the picture's lines cannot be leaned on (" + "; ".join(lines_cam["cautions"])
                            + "): an assumed camera is used instead")
        f_ = float(fov) if fov else _assumed_fov(w, h)
        cam_out.update(source="assumed", fov=f_, pitch_deg=0.0, roll_deg=0.0, reliable=False)
        pitch = 0.0
        if balance and usable:
            _, p0 = usable[0]
            d0 = None if nearness is None else sf.joint_depths(np.asarray(nearness, dtype=float), p0["keypoints"], (w, h),
                                                               kind="disparity")
            trial = sf.figure_from_picture(p0["keypoints"], (w, h), depth=d0, confidence=p0.get("confidence"),
                                           stature=stature, proportions=proportions, fov=f_)
            lean, stands = _lean(trial)
            if stands and BALANCE_MIN <= abs(lean) <= BALANCE_MAX:
                pitch = lean
        if pitch:
            pr_ = math.radians(pitch)
            cam_out.update(pitch_deg=float(pitch),
                           record=sr.camera("picture", eye=[0.0, 0.0, 0.0], target=[0.0, -math.sin(pr_), -math.cos(pr_)],
                                            fov=f_, w=w, h=h))
            assumed.append(f"camera: ASSUMED, a pinhole with a {f_:.1f} degree horizontal field of view (50 across the longer "
                           f"side; no point map, no usable lines), pitched {pitch:+.1f} degrees so that the first figure's "
                           f"weight is over its feet (it stands; a level camera had it leaning that much)")
        else:
            assumed.append(f"camera: ASSUMED, a level pinhole with a {f_:.1f} degree horizontal field of view (50 across the "
                           f"longer side; no point map, no usable lines); a picture taken from above is then read as figures "
                           f"leaning toward the camera")
    cautions += [f"camera: {c}" for c in cam_out["cautions"]]

    fits, nodes = [], []
    for n, (i, p) in enumerate(usable):
        nid = ("figure" if n == 0 else f"figure{n + 1}") if node_ids is None else str(node_ids[i])
        depth = None
        if P is not None:
            depth = sf.joint_depths(P, p["keypoints"], (w, h))
        elif nearness is not None:
            depth = sf.joint_depths(np.asarray(nearness, dtype=float), p["keypoints"], (w, h), kind="disparity")
        fit = sf.figure_from_picture(p["keypoints"], (w, h), camera=cam_out["record"], depth=depth, ground=ground_y,
                                     confidence=p.get("confidence"), stature=stature, proportions=proportions,
                                     fov=cam_out["fov"] or _assumed_fov(w, h), node_id=nid)
        if cam_out["record"] is None:
            # the first figure's fit made the assumed camera (and put the world under its feet): keep it for all
            cam_out["record"] = _renamed(fit["camera"], "picture")
            c = sp.build_camera(cam_out["record"], {"dim": 3})
            cam_out["f"] = float(c.f)
            ground = {"source": "feet", "y": 0.0}
        fits.append(fit)
        nodes.append(copy.deepcopy(fit["node"]))        # the scene's own copy: a fit's node is never moved
    if ground["source"] is None and fits:
        # a camera with a world of its own and no measured ground: the level plane under the first figure's feet
        gy = float(fits[0]["node"]["transform"]["translate"][1])
        ground = {"source": "feet", "y": 0.0, "shift": -gy}
        rec = copy.deepcopy(cam_out["record"])
        eye = list(rec["pose"]["eye"])
        eye[1] -= gy
        rec["pose"]["eye"] = eye
        if "target" in rec["pose"]:
            t = list(rec["pose"]["target"])
            t[1] -= gy
            rec["pose"]["target"] = t
        cam_out["record"] = rec
        for nd_ in nodes:
            nd_["transform"]["translate"][1] = round(nd_["transform"]["translate"][1] - gy, 6)
    if ground["source"] == "feet":
        assumed.append("ground: not measured; the level plane under the first figure's lower ankle (y = 0)")
    scene_nodes = []
    if ground["source"] is not None:
        cx = float(np.mean([n_["transform"]["translate"][0] for n_ in nodes])) if nodes else 0.0
        cz = float(np.mean([n_["transform"]["translate"][2] for n_ in nodes])) if nodes else 0.0
        scene_nodes.append(sr.node("ground", shape=sr.plane([GROUND_SIZE, GROUND_SIZE], axes=["x", "z"]),
                                   translate=[round(cx - GROUND_SIZE / 2, 6), round(float(ground.get("y", 0.0)), 6),
                                              round(cz - GROUND_SIZE / 2, 6)],
                                   kind="mask", caption="the ground the picture stands on"))
    scene_nodes += nodes
    cams = [cam_out["record"]] if cam_out["record"] is not None else []
    scene = sr.scene(dim=3, id=id, nodes=scene_nodes, cameras=cams)
    for f in fits:
        if f["ambiguous"]:
            cautions.append(f"{f['node']['id']}: the picture leaves {', '.join(f['ambiguous'])} open (toward or away "
                            f"from the viewer); other_reading() gives the other one")
        if f["depth"] is not None and f["depth"].get("inverted_suspected"):
            cautions.append(f"{f['node']['id']}: the relative depth map looks INVERTED (read as 'larger = farther' it "
                            f"explains the figure clearly better): `nearness` must be larger = nearer; negate it or pass 1 / depth")
        if f["depth"] is not None and f["depth"]["outliers"]:
            cautions.append(f"{f['node']['id']}: the depth read at {', '.join(f['depth']['outliers'])} did not fit the "
                            f"figure (something in front, or the reading fell beside the limb)")
        if f["residual"]["mean_off_heads"] > 0.15:
            cautions.append(f"{f['node']['id']}: the fitted figure misses the picture's joints by "
                            f"{f['residual']['mean_off_heads']:.2f} of a head on average: a pose the rig cannot take, or wrong joints")
    return {"scene": scene, "camera": cam_out, "ground": ground, "figures": fits, "skipped": skipped,
            "evidence": {"points": P is not None, "nearness": nearness is not None and P is None,
                         "segments": 0 if segments is None else len(segments), "people": len(ppl)},
            "cautions": cautions, "assumed": assumed, "reusable": copy.deepcopy(_REUSABLE)}


def other_reading(got):
    """The same picture with every ambiguous limb read the other way. See the module docstring."""
    if not any(f["ambiguous"] for f in got["figures"]):
        return got
    out = dict(got)
    figs, by_id = [], {}
    for f in got["figures"]:
        m = f["pair"][1] if f["ambiguous"] else f
        figs.append(m)
        by_id[f["node"]["id"]] = m["node"]
    # the other reading is fitted in the same world as the first (same camera), so a COPY of its node
    # drops in; only the "feet" ground's shift, applied to the scene's copies of the first reading's
    # nodes, has to be applied to these copies too
    scene = copy.deepcopy(got["scene"])
    for i, nd_ in enumerate(scene["nodes"]):
        if nd_["id"] in by_id:
            new = copy.deepcopy(by_id[nd_["id"]])
            if got["ground"].get("shift"):
                new["transform"]["translate"][1] = round(new["transform"]["translate"][1] + got["ground"]["shift"], 6)
            scene["nodes"][i] = new
    out["figures"] = figs
    out["scene"] = scene
    return out


def joints(got, node=None):
    """{joint: [x, y, z]}: a fitted figure's joints in the scene's world. See the module docstring."""
    if not got["figures"]:
        raise ValueError("joints: this result has no fitted figure")
    nid = node or got["figures"][0]["node"]["id"]
    ids = [n["id"] for n in got["scene"]["nodes"]]
    if nid not in ids:
        raise ValueError(f"joints: no node {nid!r} in the scene; its nodes are {ids}")
    g = sp.evaluate(got["scene"]).geom[nid]
    if not g.get("names"):
        raise ValueError(f"joints: node {nid!r} is not a figure")
    return {k: [float(a) for a in v] for k, v in zip(g["names"], g["points"])}


def camera(got):
    """The picture's camera as an nd.Camera. See the module docstring."""
    return sp.build_camera(got["camera"]["record"], got["scene"])


def turnaround(got, yaws=(0, 90, 180, 270), pitch=5.0, node=None, size=None):
    """The recovered figure drawn from other sides: [(camera record, crane-element/1 record, info), ...]."""
    if not got["figures"]:
        raise ValueError("turnaround: this result has no fitted figure")
    nid = node or got["figures"][0]["node"]["id"]
    # the ground is structure, not something to draw from the new side: it is left out of these records
    base = dict(got["scene"], nodes=[n for n in got["scene"]["nodes"] if n["id"] != "ground"])
    cam0 = got["camera"]["record"]
    w, h = (size if size is not None else (cam0["image"]["w"], cam0["image"]["h"]))
    out = []
    for y in yaws:
        cid = f"around{int(round(float(y))):03d}"
        cam = sla.camera_around(cid, base, [nid], yaw=float(y), pitch=float(pitch), w=int(w), h=int(h))
        sc = sla.with_camera(base, cam)
        rec, info = sp.project(sc, cid)
        out.append((cam, rec, info))
    return out
