"""pointer.py - `pointer` elements of a crane-element/1 record: a straight part that turns about a pivot - a lever, a clock hand, a gauge needle, a signal
arm - expanded into the boxes MOSS-Image reads. Python twin of a compiler kept in another language; both are held to
golden vectors generated from THIS file.
moss_layout.to_moss_layout calls expand() right after skeleton.expand(), before anything else reads the elements.

WHAT A POINTER IS

    {"id": "lever", "kind": "pointer", "frame": {...},
     "caption": "the red iron lever",                 # what the part IS: a noun phrase, required
     "pivot": [x, y],                                 # where it turns
     "angle": a, "length": l,                         # its far end as a CLOCK angle and a length, OR
     "tip": [x, y],                                   # its far end as a point, OR
     "points": {"pivot": [x, y], "tip": [x, y]},      # both ends as scene_project emits a `points` node
     "form": "ends" | "slanted",                      # optional, default "ends"
     "end_box": side,                                 # optional (ends), frame units
     "thickness": t,                                  # optional (slanted), frame units
     "parts": {"pivot": "...", "tip": "..."}}         # optional (ends): each end box's own caption

ANGLES are clock angles: degrees CLOCKWISE from straight UP (0 up, 90 right, 180
down, 270 left), in the frame's own units with y DOWN. "Forty degrees below level, pointing right" is 130.

WHY TWO END BOXES BY DEFAULT. MOSS takes upright boxes only. Measured (MOSS-Image, a fine-tuned checkpoint
with a turbo sampler, a lever asked at 40 degrees below level): one slanted box around the whole part read 38.1,
54.3, 57.2 and 50.3 (2 of 4 within 12 degrees: the box cannot say which diagonal); a small box on the pivot and
one on the far end, captions naming no angle, read within 10 degrees on 8 of 8 at 20, 40 and 65, and 4 of 4 under
a second camera when the ends came from the 3D kit's projection. So form "ends" (default) emits:
    '<id>.pivot'  an object box centred on the pivot
    '<id>.tip'    an object box centred on the far end
each `end_box` on a side (default: 0.26 x the length, at most 0.06 x the frame's shorter side - 50 px for a
190 px lever on an 832-wide page, the measured case), captioned from `parts` or from the caption. Form "slanted"
emits the one box of the whole part (a box along the part, `thickness` across, default 0.18 x the length,
at least 0.015 x the frame's shorter side) with the direction in words; it is kept as an option, not removed.

The pointer's own id is not an element after expansion: `ids:` names '<id>.pivot' and '<id>.tip' (ends) or
'<id>' (slanted). An end outside the frame is a problem (the compiler refuses); a box cut by the frame's edge
is clamped and listed. Messages are byte-identical in both twins.

FROM THE 3D KIT. A scene node with kind="pointer" and a `points` shape named ["pivot", "tip"] is projected by
scene_project.project() into an element of kind "pointer" whose `points` are both ends in the picture's pixels:
this file turns it into the two end boxes like any other pointer, so an angle given in a turned housing's OWN
frame reaches the page through the camera, not through words.
"""
import math

KIND = "pointer"
FORMS = ("ends", "slanted")
END_PER_LENGTH = 0.26        # an end box's side, as a share of the part's length
END_MAX_PER_FRAME = 0.06     # ... at most this share of the frame's shorter side
THICK_PER_LENGTH = 0.18      # the slanted box's width across the part
THICK_MIN_PER_FRAME = 0.015  # ... at least this share of the frame's shorter side
# clock sectors of 45 degrees, centred on each direction
DIRECTIONS = ("up", "up and to the right", "to the right", "down and to the right", "down",
              "down and to the left", "to the left", "up and to the left")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _pt(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and _num(v[0]) and _num(v[1])


def _r3(box):
    return [round(v, 3) for v in box]


def _square(c, side):
    h = side / 2.0
    return [c[0] - h, c[1] - h, c[0] + h, c[1] + h]


def _clamp(box, frame):
    w, h = frame.get("w"), frame.get("h")
    if not (_num(w) and _num(h)):
        return box, False
    nb = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
    return nb, nb != box


def _short_side(frame):
    w, h = frame.get("w"), frame.get("h")
    return float(min(w, h)) if (_num(w) and _num(h) and w > 0 and h > 0) else None


def tip(pivot, angle, length):
    """Where a part of that length, at that clock angle, ends."""
    a = math.radians(angle)
    return [pivot[0] + length * math.sin(a), pivot[1] - length * math.cos(a)]


def clock_angle(pivot, end):
    """The clock angle from pivot to end, 0 <= a < 360."""
    a = math.degrees(math.atan2(end[0] - pivot[0], -(end[1] - pivot[1]))) % 360.0
    return 0.0 if a >= 360.0 else a


def direction_words(angle):
    return DIRECTIONS[int(((angle % 360.0) + 22.5) // 45.0) % 8]


def _id(e):
    i = e.get("id")
    return repr(i) if isinstance(i, str) else "None" if i is None else str(i)


def _form(e):
    return e.get("form", "ends")


def ends(e):
    """(pivot, tip) as given, or None for either one that is not usable. A pivot comes from `pivot`, or from
    points.pivot; the far end from `tip`, from points.tip, or from `angle` + `length`."""
    pts = e.get("points") if isinstance(e.get("points"), dict) else {}
    pv = e["pivot"] if "pivot" in e else pts.get("pivot")
    pv = [float(pv[0]), float(pv[1])] if _pt(pv) else None
    t = None
    if "tip" in e:
        t = e["tip"]
    elif "tip" in pts:
        t = pts["tip"]
    elif "angle" in e or "length" in e:
        a, ln = e.get("angle"), e.get("length")
        if pv is not None and _num(a) and _num(ln) and ln > 0:
            t = tip(pv, a, ln)
    t = [float(t[0]), float(t[1])] if _pt(t) else None
    return pv, t


def problems(e):
    """What makes a pointer unusable, one message each; [] when it can be expanded."""
    i, out = _id(e), []
    cap = e.get("caption")
    if not (isinstance(cap, str) and cap.strip()):
        out.append(f"pointer {i}: needs a caption naming the part (a noun phrase such as \"the red lever\")")
    pts = e.get("points")
    if pts is not None and not isinstance(pts, dict):
        out.append(f"pointer {i}: points must be an object naming 'pivot' and 'tip'")
        pts = {}
    pts = pts or {}
    ways = [w for w, on in (("tip", "tip" in e), ("points.tip", "tip" in pts),
                            ("angle and length", "angle" in e or "length" in e)) if on]
    pv, t = ends(e)
    if pv is None:
        out.append(f"pointer {i}: needs a pivot [x, y] (or points.pivot)")
    if not ways:
        out.append(f"pointer {i}: give its far end as angle and length, as tip [x, y], or as points.tip")
    elif len(ways) > 1:
        out.append(f"pointer {i}: give its far end one way only, not as {' and as '.join(ways)}")
    elif ways[0] == "angle and length":
        if not _num(e.get("angle")):
            out.append(f"pointer {i}: angle must be a number of clock degrees (0 up, 90 right, 180 down)")
        ln = e.get("length")
        if not (_num(ln) and ln > 0):
            out.append(f"pointer {i}: length must be a number more than 0")
    elif t is None:
        out.append(f"pointer {i}: its {ways[0]} must be a point [x, y]")
    if pv is not None and t is not None and pv == t:
        out.append(f"pointer {i}: its pivot and its far end are the same point")
    if _form(e) not in FORMS:
        out.append(f"pointer {i}: form must be 'ends' or 'slanted'")
    for k in ("end_box", "thickness"):
        if k in e and not (_num(e[k]) and e[k] > 0):
            out.append(f"pointer {i}: {k} must be a number more than 0")
    parts = e.get("parts")
    if parts is not None and not (isinstance(parts, dict) and all(
            k in ("pivot", "tip") and isinstance(v, str) and v.strip() for k, v in parts.items())):
        out.append(f"pointer {i}: parts may only give 'pivot' and 'tip' a caption each")
    return out


def end_side(e, length):
    if _num(e.get("end_box")) and e["end_box"] > 0:
        return float(e["end_box"])
    side = END_PER_LENGTH * length
    short = _short_side(e.get("frame") or {})
    return min(side, END_MAX_PER_FRAME * short) if short is not None else side


def thickness(e, length):
    if _num(e.get("thickness")) and e["thickness"] > 0:
        return float(e["thickness"])
    th = THICK_PER_LENGTH * length
    short = _short_side(e.get("frame") or {})
    return max(th, THICK_MIN_PER_FRAME * short) if short is not None else th


def _part(e, suffix, box, caption, part):
    return {"id": f"{e.get('id')}{suffix}", "kind": "object", "label": "object", "bbox": _r3(box),
            "frame": dict(e.get("frame") or {}), "content": {}, "order": None, "parent": None,
            "evidence": {"grade": "derived", "source": "pointer"}, "caption": caption,
            "part_of": e.get("id"), "part": part}


def expand(els):
    """(elements, info): every `pointer` element replaced, in place in the order, by its boxes: '<id>.pivot' and
    '<id>.tip' (form "ends", the default) or '<id>' (form "slanted"), all top-level `object`s. Other elements pass
    through untouched. info: {"pointers": [{id, form, pivot, tip, angle, length, boxes: {name: box}, clamped:
    [name]}], "problems": [...], "warnings": [...]}. A pointer with problems is named in info["problems"] and
    left OUT of the elements (the caller refuses; a pointer has no bbox of its own, so leaving it in would add a
    second, misleading defect to the refusal)."""
    out, info = [], {"pointers": [], "problems": [], "warnings": []}
    for e in els:
        if not (isinstance(e, dict) and e.get("kind") == KIND):
            out.append(e)
            continue
        probs = problems(e)
        if probs:
            info["problems"] += probs      # left out: the caller refuses, and its own checks would add noise
            continue
        i, frame, form = _id(e), e.get("frame") or {}, _form(e)
        pv, t = ends(e)
        dx, dy = t[0] - pv[0], t[1] - pv[1]
        length = math.sqrt(dx * dx + dy * dy)    # not hypot: the Elixir twin computes exactly this
        angle = clock_angle(pv, t)
        cap = e["caption"].strip()
        row = {"id": e.get("id"), "form": form, "pivot": _r3(pv), "tip": _r3(t), "angle": round(angle, 3),
               "length": round(length, 3), "boxes": {}, "clamped": []}
        placed = []
        if form == "ends":
            side = end_side(e, length)
            if length < side:
                info["warnings"].append(f"pointer {i}: it is shorter than one end box, so its two end boxes overlap "
                                        f"and may be drawn as one blob; give it a smaller end_box")
            parts = e.get("parts") or {}
            for name, c in (("pivot", pv), ("tip", t)):
                other = "its free end" if name == "pivot" else "its pivot"
                where = "the pivot end" if name == "pivot" else "the free end"
                pcap = parts.get(name, "").strip() or f"{where} of {cap}, a straight bar extending from here to {other}"
                placed.append((name, "." + name, _square(c, side), pcap))
        else:
            th = thickness(e, length)
            box = [min(pv[0], t[0]) - th / 2.0, min(pv[1], t[1]) - th / 2.0,
                   max(pv[0], t[0]) + th / 2.0, max(pv[1], t[1]) + th / 2.0]
            placed.append(("part", "", box, f"{cap}, a straight bar pointing {direction_words(angle)} from its pivot"))
        bad = False
        for name, suffix, box, pcap in placed:
            nb, clamped = _clamp(box, frame)
            if not (nb[0] < nb[2] and nb[1] < nb[3]):
                info["problems"].append(f"pointer {i}: its {name} lies outside the frame")
                bad = True
                continue
            if clamped:
                row["clamped"].append(name)
            row["boxes"][name] = _r3(nb)
        if bad:
            continue
        for name, suffix, box, pcap in placed:
            out.append(_part(e, suffix, row["boxes"][name], pcap, name))
        info["pointers"].append(row)
    return out, info
