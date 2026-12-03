"""crane-element/1 `skeleton` elements: a figure given as 2D keypoints.

A figure's pose as a plain 2D point set INSIDE the shared element record, next to panels, boxes and text. Not a
ControlNet conditioning image: MOSS-Image reads a layout as boxes with captions and nothing else, so a skeleton
is EXPANDED into what MOSS reads: one `character` box for the whole figure, plus one small box per body part the
author names, each derived from the same joints with the same proportions. That shared derivation is the point.
Measured: loose part boxes are obeyed literally (two eye boxes half a head-width apart turned a head
into an eye-region crop); boxes cut from one skeleton cannot disagree with each other about how big the head is.

Stdlib only, so it can be imported where numpy is not installed:

    from structural3d import skeleton as sk
    el = sk.skeleton("keeper", "An old lighthouse keeper in a navy jumper.", {"nose": [416, 300], "neck": [416, 380], ...},
                     frame, parts={"head": "His head, in a scarlet wool cap."})
    elements, info = sk.expand([el])        # plain crane-element/1 elements; moss_layout.to_moss_layout does this itself

A twin in another language is held to the same golden vectors.

The element (every member besides these is the usual crane-element/1 one):

    kind       "skeleton"
    bbox       the whole figure's box. skeleton() derives it; a hand-written one is used as given; when absent (or not
               four numbers) expand() derives it with figure_box() and says so (info row "bbox_derived").
    caption    what the whole figure LOOKS like (appearance, clothing). Position words are not needed.
    keypoints  {joint: [x, y]} in frame.space. Joints are OpenPose's BODY-18 names (JOINTS). `l_`/`r_` are the
               FIGURE'S OWN left and right, as in OpenPose, so a side is geometry here and never a word.
               Required: nose and neck (neck = the midpoint between the shoulders). Any subset of the rest.
    parts      optional {part: caption}: which derived part boxes are placed, each with what that part looks like.
               Parts: head, torso, l_hand, r_hand, l_foot, r_foot, l_eye, r_eye. A part whose joints are missing
               is a defect, named. No `parts`: the figure box alone (plus the pose sentence). A left and a right
               part whose boxes nearly coincide are placed as one box: '<id>.hands', '<id>.feet', '<id>.eyes'.
    head_size  optional: the head's height (crown to chin) in frame.space units. Default 1.4 x |nose - neck|.
    pose_text  optional bool, default true: append pose_sentence() to the figure's caption.

Plain 2D on purpose: no depth, no rotation, no camera. A projected 3D figure would arrive here as the same point
set, which is why this is the first step toward the rotatable scene and not a detour from it.
"""

import math

KIND = "skeleton"
# OpenPose BODY-18, in its own order
JOINTS = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
BONES = (("neck", "nose"), ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
         ("neck", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
         ("neck", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
         ("nose", "r_eye"), ("r_eye", "r_ear"), ("nose", "l_eye"), ("l_eye", "l_ear"))
PARTS = ("head", "torso", "l_hand", "r_hand", "l_foot", "r_foot", "l_eye", "r_eye")
# the joints a part cannot be derived without
PART_NEEDS = {"head": ("nose", "neck"), "torso": ("l_shoulder", "r_shoulder", "l_hip", "r_hip"),
              "l_hand": ("l_wrist",), "r_hand": ("r_wrist",), "l_foot": ("l_ankle",), "r_foot": ("r_ankle",),
              "l_eye": ("l_eye",), "r_eye": ("r_eye",)}

# Proportions, in head heights (crown to chin = 1). Standard figure-drawing values, rounded. Every measurement
# behind this module was made at these values. A second figure-drawing table agrees on nose-to-shoulder-line, hand
# and pupil distance and disagrees on three, not yet tested: HEAD_CENTRE_UP 0.20 (the nose tip is 0.70 below the
# crown), EYE_BOX 0.16, FOOT_BOX 1.0.
HEAD_PER_NOSE_NECK = 1.4     # nose to the shoulder line is about 0.7 of a head height
HEAD_CENTRE_UP = 0.12        # the head's centre is this far beyond the nose, away from the neck
EYE_BOX = 0.22               # an eye with its lids and brow
HAND_BOX = 0.8               # a hand is about 0.8 of a head long
HAND_REACH = 0.4             # its centre lies this far beyond the wrist, along the forearm
FOOT_BOX = 0.9
FOOT_REACH = 0.25            # beyond the ankle, along the shin
TORSO_PAD = 0.3
FIGURE_PAD = 0.15
EYES_APART = 0.27            # pupil to pupil, frontal, in head heights (0.42 of head WIDTH)
EYES_APART_RANGE = (0.17, 0.37)   # outside this a warning: a three-quarter view narrows it, nothing widens it
STATURE_RANGE = (4.5, 9.0)   # nose-to-ankle chain in head heights for a whole figure, generous on both sides
LIMB_RATIO_MAX = 1.6         # left against right segment length; more is foreshortening or a slip
# A left and a right part whose boxes nearly coincide (two hands folded together, two feet side by side seen from
# the side) are placed as ONE box under the pair's name. Measured: two hand boxes 10 px apart
# with the same caption drew one mitten, not two.
PAIRS = (("hands", "l_hand", "r_hand"), ("feet", "l_foot", "r_foot"), ("eyes", "l_eye", "r_eye"))
PAIR_MERGE_IOU = 0.5


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _pt(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and _num(v[0]) and _num(v[1])


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(a, b):
    """The unit vector from a to b, or (0, 0) when they coincide."""
    d = _dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d) if d > 0 else (0.0, 0.0)


def _square(c, side):
    h = side / 2.0
    return [c[0] - h, c[1] - h, c[0] + h, c[1] + h]


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _r3(box):
    return [round(v, 3) for v in box]


def _iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def placed_parts(el):
    """[(name, box, caption)] for the parts the element names, in PARTS order, boxes not clamped. A left and a
    right part whose boxes overlap at IoU >= PAIR_MERGE_IOU come out once, under the pair's name (hands, feet,
    eyes), at the position of the pair's first part, on the union of the two boxes; the caption is the shared
    one, or the two joined by a space."""
    parts = el.get("parts") or {}
    rows = [(p, part_box(el, p), parts[p].strip()) for p in PARTS if isinstance(parts.get(p), str) and part_box(el, p)]
    for name, left, right in PAIRS:
        lr = [r for r in rows if r[0] in (left, right)]
        if len(lr) == 2 and _iou(lr[0][1], lr[1][1]) >= PAIR_MERGE_IOU:
            cap = lr[0][2] if lr[0][2] == lr[1][2] else lr[0][2] + " " + lr[1][2]
            i = rows.index(lr[0])
            rows = [r for r in rows if r not in lr]
            rows.insert(i, (name, _union([lr[0][1], lr[1][1]]), cap))
    return rows


def head_size(el):
    """The head's height in frame.space units: `head_size` when given, else 1.4 x |nose - neck|."""
    hs = el.get("head_size")
    if _num(hs) and hs > 0:
        return float(hs)
    kp = el["keypoints"]
    return HEAD_PER_NOSE_NECK * _dist(kp["nose"], kp["neck"])


def part_box(el, part):
    """[x0, y0, x1, y1] of one derived part in frame.space (not clamped), or None when its joints are missing."""
    kp = el.get("keypoints") or {}
    if part not in PART_NEEDS or any(not _pt(kp.get(j)) for j in PART_NEEDS[part] + ("nose", "neck")):
        return None
    s = head_size(el)
    if part == "head":
        u = _unit(kp["neck"], kp["nose"])
        return _square((kp["nose"][0] + HEAD_CENTRE_UP * s * u[0], kp["nose"][1] + HEAD_CENTRE_UP * s * u[1]), s)
    if part == "torso":
        b = _union([[kp[j][0], kp[j][1], kp[j][0], kp[j][1]] for j in PART_NEEDS["torso"]])
        p = TORSO_PAD * s
        return [b[0] - p, b[1] - p, b[2] + p, b[3] + p]
    side = part[0]
    if part.endswith("_eye"):
        return _square(kp[part], EYE_BOX * s)
    if part.endswith("_hand"):
        w, e = kp[side + "_wrist"], kp.get(side + "_elbow")
        u = _unit(e, w) if _pt(e) else (0.0, 0.0)
        return _square((w[0] + HAND_REACH * s * u[0], w[1] + HAND_REACH * s * u[1]), HAND_BOX * s)
    a, k = kp[side + "_ankle"], kp.get(side + "_knee")
    u = _unit(k, a) if _pt(k) else (0.0, 0.0)
    return _square((a[0] + FOOT_REACH * s * u[0], a[1] + FOOT_REACH * s * u[1]), FOOT_BOX * s)


def figure_box(el):
    """The whole figure's box: every joint and every derivable part box, padded by 0.15 of a head, clamped to the
    frame when the element has one. Every part (not only head, hands and feet): the torso box is padded 0.3 of a
    head past the hips, so a half-length figure's own bbox left out its torso and warnings() said so."""
    kp = el["keypoints"]
    boxes = [[p[0], p[1], p[0], p[1]] for p in kp.values() if _pt(p)]
    boxes += [b for b in (part_box(el, p) for p in PARTS) if b]
    b = _union(boxes)
    p = FIGURE_PAD * head_size(el)
    b = [b[0] - p, b[1] - p, b[2] + p, b[3] + p]
    f = el.get("frame") or {}
    if _num(f.get("w")) and _num(f.get("h")):
        b = [max(0.0, b[0]), max(0.0, b[1]), min(float(f["w"]), b[2]), min(float(f["h"]), b[3])]
    return _r3(b)


def skeleton(id, caption, keypoints, frame, parts=None, *, bbox=None, grade="derived", source="skeleton", **extra):
    """A `skeleton` element. `bbox` defaults to figure_box(). Extra members (head_size, pose_text, ...) are kept."""
    el = {"id": id, "kind": KIND, "bbox": None, "frame": dict(frame), "content": {}, "order": None, "parent": None,
          "evidence": {"grade": grade, "source": source}, "caption": caption,
          "keypoints": {j: [float(p[0]), float(p[1])] for j, p in keypoints.items()}}
    if parts:
        el["parts"] = dict(parts)
    el.update(extra)
    el["bbox"] = [float(v) for v in bbox] if bbox is not None else figure_box(el)
    return el


def problems(el):
    """What makes a skeleton element unusable, as strings ([] = usable). Named all at once."""
    eid = el.get("id")
    kp = el.get("keypoints")
    if not isinstance(kp, dict) or not kp:
        return [f"skeleton {eid!r} has no 'keypoints' ({{joint: [x, y]}}; joints: {', '.join(JOINTS)})"]
    out = []
    unknown = sorted(j for j in kp if j not in JOINTS)
    if unknown:
        out.append(f"skeleton {eid!r}: unknown joint(s) {unknown}; the joints are {', '.join(JOINTS)} "
                   f"(l_/r_ are the figure's own left and right)")
    bad = sorted(j for j, p in kp.items() if j in JOINTS and not _pt(p))
    if bad:
        out.append(f"skeleton {eid!r}: joint(s) {bad} are not [x, y] numbers")
    missing = [j for j in ("nose", "neck") if j not in kp]
    if missing:
        out.append(f"skeleton {eid!r} needs both 'nose' and 'neck' (the head's size and direction come from them); "
                   f"missing {missing}")
    if out:
        return out
    if head_size(el) <= 0:
        return [f"skeleton {eid!r}: nose and neck are the same point, so the head has no size; move one or set 'head_size'"]
    parts = el.get("parts")
    if parts is not None and not isinstance(parts, dict):
        return [f"skeleton {eid!r}: 'parts' must be an object {{part: caption}}; parts: {', '.join(PARTS)}"]
    for part, cap in (parts or {}).items():
        if part not in PARTS:
            out.append(f"skeleton {eid!r}: unknown part {part!r}; the parts are {', '.join(PARTS)}")
        elif not (isinstance(cap, str) and cap.strip()):
            out.append(f"skeleton {eid!r}: part {part!r} needs a caption saying what it looks like")
        elif part_box(el, part) is None:
            out.append(f"skeleton {eid!r}: part {part!r} needs joint(s) {list(PART_NEEDS[part])}, which are not all given")
    f = el.get("frame") or {}
    if _num(f.get("w")) and _num(f.get("h")):
        outside = sorted(j for j, p in kp.items() if not (0 <= p[0] <= f["w"] and 0 <= p[1] <= f["h"]))
        if outside:
            out.append(f"skeleton {eid!r}: joint(s) {outside} lie outside its {f['w']}x{f['h']} frame; "
                       f"leave out a joint that is out of the picture")
    return out


def warnings(el):
    """Proportions a body does not have, as strings. Never a refusal: foreshortening is legitimate, and this is
    a plain 2D check that cannot tell a foreshortened arm from a slip."""
    kp, s, eid, out = el["keypoints"], head_size(el), el.get("id"), []
    if "l_eye" in kp and "r_eye" in kp:
        r = _dist(kp["l_eye"], kp["r_eye"]) / s
        if not (EYES_APART_RANGE[0] <= r <= EYES_APART_RANGE[1]):
            out.append(f"skeleton {eid!r}: the eyes are {r:.2f} of the head's height apart; a face seen from the front has "
                       f"about {EYES_APART} (measured: eye boxes too far apart for their head are obeyed, and "
                       f"the head is lost). Move the eyes or set 'head_size'.")
    for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle")):
        js = ["l_" + a, "l_" + b, "r_" + a, "r_" + b]
        if all(j in kp for j in js):
            l, r = _dist(kp[js[0]], kp[js[1]]), _dist(kp[js[2]], kp[js[3]])
            if min(l, r) > 0 and max(l, r) / min(l, r) > LIMB_RATIO_MAX:
                out.append(f"skeleton {eid!r}: {a}-{b} is {l:.0f} on the left and {r:.0f} on the right; fine if one "
                           f"limb points at the viewer, a slip otherwise")
    chain = ["nose", "neck"]
    for side in ("l", "r"):
        legs = [side + "_hip", side + "_knee", side + "_ankle"]
        if all(j in kp for j in legs):
            c = chain + legs
            st = sum(_dist(kp[c[i]], kp[c[i + 1]]) for i in range(len(c) - 1)) / s
            if not (STATURE_RANGE[0] <= st <= STATURE_RANGE[1]):
                out.append(f"skeleton {eid!r}: nose to {side}_ankle along the body is {st:.1f} head heights; an adult "
                           f"is about 6.5 to 7 (a child or a cartoon figure fewer)")
            break
    for part, b, _cap in placed_parts(el):
        if b:
            # the box expand() emits, clamped to the frame as figure_box() clamps the bbox: unclamped, a hand at
            # the frame's edge "left" skeleton()'s own bbox and the advice named the function that made it
            b = _clamp(b, el.get("frame") or {})[0]
        bb = el.get("bbox")
        if b and isinstance(bb, list) and len(bb) == 4 and (b[0] < bb[0] - 0.5 or b[1] < bb[1] - 0.5 or b[2] > bb[2] + 0.5 or b[3] > bb[3] + 0.5):
            out.append(f"skeleton {eid!r}: its {part} box leaves the figure's own bbox; a part box on or over the figure's "
                       f"edge doubled the figure in a measured render. Widen the bbox (figure_box() gives one that holds every part).")
    return out


def _arm_state(kp, side, up):
    sh, wr = kp.get(side + "_shoulder"), kp.get(side + "_wrist")
    if not (_pt(sh) and _pt(wr)):
        return None
    el = kp.get(side + "_elbow")
    length = (_dist(sh, el) + _dist(el, wr)) if _pt(el) else _dist(sh, wr)
    if length <= 0:
        return None
    along = (wr[0] - sh[0]) * up[0] + (wr[1] - sh[1]) * up[1]
    across = abs((wr[0] - sh[0]) * -up[1] + (wr[1] - sh[1]) * up[0])
    beyond_nose = (wr[0] - kp["nose"][0]) * up[0] + (wr[1] - kp["nose"][1]) * up[1]
    if beyond_nose > 0:
        return "raised above the head"
    if along < -0.6 * length:
        return "held down by the side"
    if across > 0.7 * length:
        return "stretched out to the side"
    return "bent"


def pose_sentence(el):
    """One plain sentence for the pose, from the joints alone, in words a caption would use. No left or right: the
    boxes carry the sides (measured: LEFT/RIGHT as words were followed 5 times in 27). '' when the
    joints say too little."""
    kp = el["keypoints"]
    hips = [kp[j] for j in ("l_hip", "r_hip") if _pt(kp.get(j))]
    ankles = [kp[j] for j in ("l_ankle", "r_ankle") if _pt(kp.get(j))]
    base = hips or ankles
    if base:
        root = (sum(p[0] for p in base) / len(base), sum(p[1] for p in base) / len(base))
        up = _unit(root, kp["neck"])
    else:
        up = _unit(kp["neck"], kp["nose"])
    if up == (0.0, 0.0):
        return ""
    lean = abs(math.degrees(math.atan2(up[0], -up[1])))      # 0 = head straight up the picture
    bits = []
    if lean <= 25:
        bits.append("upright" if base else "head upright")
    elif lean <= 65:
        bits.append("leaning over" if base else "head leaning")
    elif lean <= 115:
        if base:
            end = "right" if up[0] > 0 else "left"
            other = "left" if up[0] > 0 else "right"
            bits.append(f"lying stretched out, the head at the {end} end and the feet at the {other} end")
        else:
            bits.append("head on its side")
    else:
        bits.append("upside down")
    arms = [a for a in (_arm_state(kp, "l", up), _arm_state(kp, "r", up)) if a]
    if len(arms) == 2:
        bits.append(f"both arms {arms[0]}" if arms[0] == arms[1] else f"one arm {arms[0]}, the other {arms[1]}")
    elif arms:
        bits.append(f"one arm {arms[0]}")
    if _pt(kp.get("l_ankle")) and _pt(kp.get("r_ankle")) and lean <= 65:
        apart = abs((kp["l_ankle"][0] - kp["r_ankle"][0]) * -up[1] + (kp["l_ankle"][1] - kp["r_ankle"][1]) * up[0])
        if apart > 1.5 * head_size(el):
            bits.append("feet wide apart")
    if _pt(kp.get("l_eye")) and _pt(kp.get("r_eye")):
        e = _unit(kp["r_eye"], kp["l_eye"])
        tilt = abs(math.degrees(math.asin(max(-1.0, min(1.0, e[0] * up[0] + e[1] * up[1])))))
        if tilt > 10:
            bits.append("the head tilted to one side")
    s = ", ".join(bits)
    return s[0].upper() + s[1:] + "."


def _clamp(box, frame):
    w, h = frame.get("w"), frame.get("h")
    if not (_num(w) and _num(h)):
        return box, False
    nb = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
    return nb, nb != box


def expand(els, pose_text=None):
    """(elements, info): every `skeleton` element replaced, in place in the order, by a `character` element for
    the whole figure (same id, the skeleton kept under `skeleton`) followed by one `object` element per named
    part (id '<id>.<part>', `part_of` the figure), all top-level, figure first so that the parts are painted
    over it; a left and a right part whose boxes nearly coincide are ONE element ('<id>.hands', see placed_parts).
    Other elements pass through untouched; bbox: derived (figure_box) when absent. info: {"skeletons": [{id,
    head_size, pose, parts: {part: box}, clamped: [part], bbox_derived}], "problems": [...], "warnings": [...]}. A skeleton with problems is left as it is
    and named in info["problems"]; the caller refuses. `pose_text` overrides every element's own member."""
    out, info = [], {"skeletons": [], "problems": [], "warnings": []}
    for e in els:
        if not (isinstance(e, dict) and e.get("kind") == KIND):
            out.append(e)
            continue
        probs = problems(e)
        if probs:
            info["problems"] += probs
            out.append(e)
            continue
        info["warnings"] += warnings(e)
        frame = e.get("frame") or {}
        want_pose = pose_text if pose_text is not None else e.get("pose_text", True)
        pose = pose_sentence(e)
        cap = (e.get("caption") or e.get("desc") or "").strip()
        fig = {k: v for k, v in e.items() if k not in ("keypoints", "parts", "pose_text", "head_size")}
        fig["kind"] = "character"
        fig["skeleton"] = {"keypoints": e["keypoints"], "head_size": round(head_size(e), 3)}
        bb = e.get("bbox")
        bbox_derived = not (isinstance(bb, list) and len(bb) == 4 and all(_num(v) for v in bb))
        if bbox_derived:
            fig["bbox"] = figure_box(e)
        if cap:
            fig["caption"] = (cap + " " + pose) if (want_pose and pose) else cap
        elif want_pose and pose:
            fig["caption"] = pose
        out.append(fig)
        row = {"id": e.get("id"), "head_size": round(head_size(e), 3), "pose": pose, "parts": {}, "clamped": [],
               "bbox_derived": bbox_derived}
        for part, pbox, pcap in placed_parts(e):
            box, clamped = _clamp(pbox, frame)
            if not (box[0] < box[2] and box[1] < box[3]):
                info["problems"].append(f"skeleton {e.get('id')!r}: its {part} lies outside the frame")
                continue
            if clamped:
                row["clamped"].append(part)
            row["parts"][part] = _r3(box)
            out.append({"id": f"{e.get('id')}.{part}", "kind": "object", "label": "object", "bbox": _r3(box),
                        "frame": dict(frame), "content": {}, "order": None, "parent": None,
                        "evidence": {"grade": "derived", "source": "skeleton"},
                        "caption": pcap.strip(), "part_of": e.get("id"), "part": part})
        info["skeletons"].append(row)
    return out, info
