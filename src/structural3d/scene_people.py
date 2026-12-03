"""scene_people: a picture with SEVERAL people -> who gets a full individual fit (main), who is background
(crowd: a cheap fit, a shared template body downstream), and which detections are not one fittable person at
all (rejected: reported as a presence, never fitted). Then one scene with all of them in one camera.

    from structural3d import scene_lift as sl, scene_people as spe
    people = sl.read_openpose(pose_json, w, h)
    got = spe.scene_from_people((w, h), people, points=points)          # points: MoGe's (H, W, 3), optional
    got["mode"]                     # "ensemble" (<= MAIN_MAX eligible people) or "crowd"
    [(p["index"], p["role"], p["why"]) for p in got["people"]]
    got["main"], got["crowd"]       # scene_fit fits; got["scene"] holds every fitted figure
    got["scale_hint"]               # median fitted stature / 1.70: how far the map's metric scale looks off

triage(size, people, points=None, intent=None, ...) -> {"mode", "people": [...], "eligible": n}  (no fitting)
plausible(kp, size, points=None) -> (ok, [reasons], T)                                          (one person)
distinctiveness(kps) -> [float]  each person's 2D pose distance to the group's median pose, in torso lengths

WHY (measured on 16 multi-person renders and ten real single figures): scene_picture fits
every detected person as an individual. In a crowd that breaks first at the DETECTOR: OpenPose's grouping stitches
joints of two or three villagers into one "person" (a 9.75 m figure on g_04), and back-row heads arrive with 4 to 9
joints; those became fits 3 to 10 m tall. Main-vs-crowd is a judgment, so the rule is in three layers:
  1. is this detection ONE fittable person (joints present, 2D bone ratios a body can have, torso joints at one
     depth in the point map)?                                                   -> else rejected
  2. how many people (detections with >= PRESENT_JOINTS joints)? <= MAIN_MAX: an ensemble, everyone is main. More: a crowd, and only STANDOUTS are main:
     people whose pose differs from the group's (pose distinctiveness >= STANDOUT x the group median), at most
     MAX_STANDOUTS. A crowd doing one thing in unison has no standouts.
  3. intent beats geometry: `intent` = a crane-element/1 record (or its element list). A `character` element
     whose box overlaps a detection (IoU >= INTENT_IOU) makes that person main; a character element covering the
     whole group (its caption names a group, or it overlaps >= 3 detections) makes them crowd.
  A post-fit check then demotes fits that failed (joint residual > FIT_RESID heads, or stature outside
  STATURE_BAND x the picture's median) to rejected, with the reason.
Limits: geometry cannot know which person a prose caption names; distinctiveness only finds named people who DO
something different. Several people are still fitted one by one (no person-to-person occlusion reasoning beyond
dropping torso readings that sit far in front of the person's own torso).
"""

import copy
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    pass

from . import scene_fit as sf          # noqa: E402
from . import scene_picture as spi     # noqa: E402
from . import scene_record as sr       # noqa: E402

__all__ = ["triage", "plausible", "distinctiveness", "scene_from_people", "BODY14", "MAIN_MAX"]

BODY14 = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle")
#: at most this many eligible people -> an ensemble (everyone main)
MAIN_MAX = 4
#: a detection counts as a person present (for the ensemble/crowd mode) with at least this many joints
PRESENT_JOINTS = 4
#: a fittable person has at least this many of BODY14
MIN_JOINTS = 10
#: 2D bone-length ceilings in torso lengths T = |neck - mid-hip| (foreshortening only shortens a bone)
MAX_ARM_T, MAX_LEG_T, MAX_SHOULDERS_T, MAX_HEAD_T, MAX_REACH_T = 0.9, 1.3, 1.2, 0.8, 1.8
#: torso joints (neck, shoulders, hips) of one body lie within this depth spread (m) in a point map
MAX_TORSO_SPREAD = 0.40
#: crowd mode: standout when distinctiveness >= STANDOUT x the group median; at most MAX_STANDOUTS
STANDOUT = 2.0
MAX_STANDOUTS = 3
#: intent: a layout element names a detection when their boxes overlap at least this much
INTENT_IOU = 0.3
#: post-fit: a fit is failed past this joint residual (heads) or outside this band x the median stature
FIT_RESID = 0.06
STATURE_BAND = (0.7, 1.4)
#: the stature the population is scaled to in scale_hint
POPULATION_STATURE = 1.70

_ARMS = (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"))
_LEGS = (("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"))
_TORSO = ("neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip")
_POSE = ("nose", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "r_hip", "r_knee",
         "l_hip", "l_knee")


def _kp(p):
    return p["keypoints"] if isinstance(p, dict) and "keypoints" in p else p


def _torso(kp):
    hips = [np.asarray(kp[k], float) for k in ("l_hip", "r_hip") if k in kp]
    if "neck" not in kp or not hips:
        return None, None
    mid = np.mean(hips, axis=0)
    return float(np.linalg.norm(mid - np.asarray(kp["neck"], float))), mid


def _box(kp):
    a = np.asarray(list(kp.values()), dtype=float)
    return [float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def plausible(kp, size, points=None):
    """Is this detection ONE fittable person? -> (ok, [reasons it is not, or notes when ok], T in pixels or None).
    The torso-depth spread is a NOTE, not a reason: pre-registered as a rejection (two bodies' joints read at two
    depths), it fired on 27 real single people, always for occlusion (hips behind a counter or behind
    the person in front), while every merged skeleton was caught by the 2D bone checks."""
    kp = _kp(kp)
    why, notes = [], []
    if "neck" not in kp or not any(k in kp for k in ("l_shoulder", "r_shoulder")) or not any(
            k in kp for k in ("l_hip", "r_hip")):
        return False, ["no neck, shoulder or hip: no torso to fit"], None
    n = sum(1 for k in BODY14 if k in kp)
    if n < MIN_JOINTS:
        why.append(f"{n} of 14 body joints (< {MIN_JOINTS})")
    T, _ = _torso(kp)
    if not T or T < 1.0:
        return False, why + ["neck and hips coincide"], None

    def L(a, b):
        return math.dist(kp[a], kp[b]) / T if a in kp and b in kp else 0.0
    for a, b in _ARMS:
        if L(a, b) > MAX_ARM_T:
            why.append(f"{a}-{b} {L(a, b):.2f} torso lengths (> {MAX_ARM_T}): joints of two people?")
    for a, b in _LEGS:
        if L(a, b) > MAX_LEG_T:
            why.append(f"{a}-{b} {L(a, b):.2f} torso lengths (> {MAX_LEG_T}): joints of two people?")
    if L("l_shoulder", "r_shoulder") > MAX_SHOULDERS_T:
        why.append(f"shoulders {L('l_shoulder', 'r_shoulder'):.2f} torso lengths apart (> {MAX_SHOULDERS_T})")
    if L("nose", "neck") > MAX_HEAD_T:
        why.append(f"nose-neck {L('nose', 'neck'):.2f} torso lengths (> {MAX_HEAD_T})")
    nx = float(kp["neck"][0])
    reach = max(abs(float(v[0]) - nx) for v in kp.values()) / T
    if reach > MAX_REACH_T:
        why.append(f"a joint {reach:.2f} torso lengths sideways from the neck (> {MAX_REACH_T})")
    if points is not None:
        d = sf.joint_depths(points, {k: kp[k] for k in _TORSO if k in kp}, size)["values"]
        if len(d) >= 3:
            spread = max(d.values()) - min(d.values())
            if spread > MAX_TORSO_SPREAD:
                notes.append(f"torso joints {spread:.2f} m apart in depth (> {MAX_TORSO_SPREAD}): something in front "
                             f"of part of the torso (a counter, the person in front, a hand)")
    return (not why), why + notes if why else notes, T


def distinctiveness(kps):
    """Each person's normalised 2D pose (joints minus the neck, over T) against the group's per-joint median:
    the mean distance over the joints both have, in torso lengths. None for a person without a torso."""
    norm = []
    for kp in kps:
        kp = _kp(kp)
        T, _ = _torso(kp)
        if not T:
            norm.append(None)
            continue
        n = np.asarray(kp["neck"], float)
        norm.append({k: (np.asarray(kp[k], float) - n) / T for k in _POSE if k in kp})
    med = {}
    for k in _POSE:
        vals = [p[k] for p in norm if p is not None and k in p]
        if len(vals) >= 2:
            med[k] = np.median(np.asarray(vals), axis=0)
    out = []
    for p in norm:
        if p is None:
            out.append(None)
            continue
        ds = [float(np.linalg.norm(p[k] - med[k])) for k in p if k in med]
        out.append(float(np.mean(ds)) if ds else None)
    return out


def _intent_elements(intent):
    if intent is None:
        return []
    els = intent.get("elements", []) if isinstance(intent, dict) else list(intent)
    return [e for e in els if e.get("kind") == "character" and "bbox" in e]


def triage(size, people, points=None, intent=None, main_max=MAIN_MAX, standout=STANDOUT, max_standouts=MAX_STANDOUTS):
    """Decide main / crowd / rejected per detected person, with the reason. No fitting."""
    ppl = [people] if isinstance(people, dict) and "keypoints" in people else list(people)
    rows = []
    for i, p in enumerate(ppl):
        ok, why, T = plausible(p, size, points)
        rows.append({"index": i, "role": None if ok else "rejected", "why": "" if ok else "; ".join(why),
                     "notes": why if ok else [],
                     "torso_px": T, "box": _box(_kp(p)), "distinctiveness": None, "source": "geometry"})
    elig = [r for r in rows if r["role"] is None]
    # how crowded the picture is counts every detected person (>= PRESENT_JOINTS joints), fittable or not: a
    # pre-registered count of ELIGIBLE people put 3 of 4 control crowds (7 to 9 detections) in ensemble mode
    present = sum(1 for p in ppl if len(_kp(p)) >= PRESENT_JOINTS)
    mode = "ensemble" if present <= main_max else "crowd"
    if mode == "ensemble":
        for r in elig:
            r["role"], r["why"] = "main", f"one of {present} people in the picture (<= {main_max}): an ensemble"
    else:
        dist = distinctiveness([_kp(ppl[r["index"]]) for r in elig])
        vals = [d for d in dist if d is not None]
        med = float(np.median(vals)) if vals else 0.0
        for r, d in zip(elig, dist):
            r["distinctiveness"] = None if d is None else round(d / med, 3) if med > 0 else None
        cands = sorted([r for r in elig if r["distinctiveness"] is not None and r["distinctiveness"] >= standout],
                       key=lambda r: -r["distinctiveness"])[:max_standouts]
        for r in elig:
            if r in cands:
                r["role"], r["why"] = "main", (f"a standout in a crowd of {present}: pose {r['distinctiveness']:.2f}"
                                               f" x the group's median distance from the common pose")
            else:
                r["role"], r["why"] = "crowd", (f"one of a crowd of {present} (> {main_max}); pose "
                                                f"{r['distinctiveness'] if r['distinctiveness'] is not None else '?'}"
                                                f" x median, under {standout}")
    els = _intent_elements(intent)
    for e in els:
        eb = [float(v) for v in e["bbox"]]
        hits = [r for r in rows if r["role"] != "rejected" and _iou(eb, r["box"]) >= INTENT_IOU]
        over = [r for r in rows if r["role"] != "rejected" and _iou(eb, r["box"]) > 0.05]
        groupish = any(w in str(e.get("caption", "")).lower() for w in ("group", "crowd", "villagers", "people"))
        if groupish or len(over) >= 3:
            for r in over:
                if r["source"] != "intent":
                    r["role"], r["why"], r["source"] = "crowd", f"intent: inside the group element {e.get('id')!r}", "intent"
        else:
            for r in hits:
                r["role"], r["why"], r["source"] = "main", f"intent: named by the element {e.get('id')!r}", "intent"
    return {"mode": mode, "people": rows, "eligible": len(elig), "present": present, "intent_elements": len(els)}


def scene_from_people(size, people, points=None, intent=None, id="picture", **kw):
    """Triage, then fit: main people with scene_fit's full fit (build fitted, both readings), crowd people with
    proportions fixed to average, both in ONE camera (the first call's). Rejected people become presences."""
    ppl = [people] if isinstance(people, dict) and "keypoints" in people else list(people)
    tri = triage(size, ppl, points=points, intent=intent)
    rows = tri["people"]
    mains = [r for r in rows if r["role"] == "main"]
    crowd = [r for r in rows if r["role"] == "crowd"]
    P = None if points is None else np.asarray(points, dtype=float)
    first = mains or crowd
    got_m = got_c = None
    cam = kw.pop("camera", None)
    if mains:
        got_m = spi.scene_from_picture(size, [ppl[r["index"]] for r in mains], points=P, camera=cam, id=id,
                                       node_ids=[f"main{r['index']}" for r in mains], **kw)
        cam = got_m["camera"]["record"]
    if crowd:
        kc = dict(kw, proportions=None)
        got_c = spi.scene_from_picture(size, [ppl[r["index"]] for r in crowd], points=P, camera=cam, id=id,
                                       node_ids=[f"crowd{r['index']}" for r in crowd], **kc)
    base = got_m or got_c
    fits = {}
    for g, grp in ((got_m, mains), (got_c, crowd)):
        if g is None:
            continue
        skipped = {s["index"] for s in g["skipped"]}
        k = 0
        for j, r in enumerate(grp):
            if j in skipped:
                r["role"], r["why"] = "rejected", "scene_picture skipped it: " + next(
                    s["why"] for s in g["skipped"] if s["index"] == j)
                continue
            fits[r["index"]] = g["figures"][k]
            k += 1
    # post-fit sanity, relative to the picture's own median stature (a map's metric scale is loose)
    stats = [f["stature"] for f in fits.values()]
    med = float(np.median(stats)) if stats else None
    for r in rows:
        f = fits.get(r["index"])
        if f is None:
            continue
        bad = []
        if f["residual"]["mean_off_heads"] > FIT_RESID:
            bad.append(f"joint residual {f['residual']['mean_off_heads']:.3f} heads (> {FIT_RESID})")
        if med and len(stats) >= 3 and not (STATURE_BAND[0] * med <= f["stature"] <= STATURE_BAND[1] * med):
            bad.append(f"stature {f['stature']:.2f} m against the picture's median {med:.2f}")
        if bad:
            r["role"], r["why"] = "rejected", "fit failed: " + "; ".join(bad)
            del fits[r["index"]]
    # the scale hint from the fits that SURVIVED (a real picture's seven detections all failed and the hint still
    # said 2.09 from the failed ones)
    kept = [f["stature"] for f in fits.values()]
    med = float(np.median(kept)) if kept else None
    for r in rows:
        r["node"] = fits[r["index"]]["node"]["id"] if r["index"] in fits else None
        if r["role"] == "rejected" and P is not None:
            kp = _kp(ppl[r["index"]])
            k = next((j for j in ("nose", "neck", "l_shoulder", "r_shoulder") if j in kp), None)
            if k:
                H, W = P.shape[:2]
                x, y = kp[k]
                i, j = int(float(x) * W / size[0]), int(float(y) * H / size[1])
                if 0 <= i < W and 0 <= j < H and np.all(np.isfinite(P[j, i])):
                    r["presence"] = {"joint": k, "camera_point": [round(float(v), 4) for v in P[j, i]]}
    if base is None:
        return {"scene": None, "camera": None, "ground": None, "mode": tri["mode"], "people": rows, "main": [],
                "crowd": [], "scale_hint": None, "cautions": ["no eligible person to fit"], "assumed": []}
    keep = {fits[i]["node"]["id"] for i in fits}
    nodes = []
    for g in (got_m, got_c):
        if g is None:
            continue
        for nd_ in g["scene"]["nodes"]:
            if nd_["id"] == "ground":
                if g is base:
                    nodes.insert(0, copy.deepcopy(nd_))
            elif nd_["id"] in keep:
                nodes.append(copy.deepcopy(nd_))
    scene = sr.scene(dim=3, id=id, nodes=nodes, cameras=copy.deepcopy(base["scene"].get("cameras", [])))
    cautions = list(base["cautions"]) + ([] if got_c is None or got_c is base else
                                         [c for c in got_c["cautions"] if c not in base["cautions"]])
    for r in rows:
        if r["role"] == "rejected":
            cautions.append(f"person {r['index']} not fitted: {r['why']}")
    return {"scene": scene, "camera": base["camera"], "ground": base["ground"], "mode": tri["mode"], "people": rows,
            "main": [fits[r["index"]] for r in rows if r["role"] == "main" and r["index"] in fits],
            "crowd": [fits[r["index"]] for r in rows if r["role"] == "crowd" and r["index"] in fits],
            "median_stature": med, "scale_hint": None if med is None else round(med / POPULATION_STATURE, 3),
            "cautions": cautions, "assumed": list(base["assumed"]) + ["crowd people: proportions fixed to the average"]}
