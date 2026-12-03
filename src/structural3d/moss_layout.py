"""crane-element/1 -> MOSS-Image layout prompt.

The Python twin of a layout compiler kept in another language; both are held to the same golden vectors. A
separate module, not part of page_record.py, because page_record.py is pinned byte-for-byte to a copy that
another service runs. Stdlib only, so it can be imported where numpy is not installed:

    from structural3d import moss_layout as ml
    prompt, info = ml.to_moss_layout(record, "whole-image caption", 1024, 1024)

Both twins are held to golden vectors computed with OpenMOSS's own compiler, exactly.
"""

import json

from .page_record import children, _num
from . import skeleton as _skeleton
from . import pointer as _pointer

# ---------- a record as a MOSS-Image layout prompt (the generation side) ----------
#
# MOSS-Image (OpenMOSS, arXiv 2610.23374) was trained on a box layout serialized as JSON in its
# prompt: {"summary":{"caption":..},"items":[{label, caption, text?, palette?, bbox}],
# "bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}. Its own compiler
# (github.com/OpenMOSS/MOSS-Image skills/moss-image-prompt-enhancer/scripts/compile_prompt.py, read
# at commit 6be44530) takes the SAME box convention as this record (pixels, top-left origin,
# xyxy) and moves the origin to the canvas centre in yxyx order: floor the left/top edge, ceil the
# right/bottom edge, then subtract W//2 and H//2. ComfyUI's core MOSSImageLayoutPrompt emits the same
# string but routes the boxes through a 0-1000 grid first, so it can differ by about W/1000 px.
# The twin in the other language is held to the same vectors.

MOSS_LABELS = ("object", "character", "text")
_NOT_TEXT_KINDS = ("figure", "mask", "image", "photo", "illustration")
_KIND_CAPTION = {
    "heading": "A heading in large, bold type.",
    "paragraph": "A block of body text in a clean, legible typeface.",
    "text": "A block of body text in a clean, legible typeface.",
    "caption": "A short caption line in small type.",
    "table": "A table of rows and columns with clear, legible type.",
    "figure": "An illustration.",
    "furniture": "A small running header or footer line.",
    "panel": "A panel of the composition.",
    "bubble": "A speech bubble.",
}


# What holds a text element's words, and the measured phrase each kind compiles to (16 of 16 text boxes were drawn
# as boxes with the caption_box phrase, 0 of 16 with "a speech bubble ..."). Never a "no X" form: a render whose
# negative prompt is read refuses a negation (the host's conditioning check did, for every layout with a container);
# the negation-free caption_box and none lines are measured (16 of 16 each). Edit only with a render behind it;
# mirrored in the twin.
CONTAINERS = {
    "caption_box": "a flat rectangular narration box, the narrator's voice",
    "speech_balloon": "a speech balloon with a tail pointing to the speaker",
    "none": "bare lettering set directly on the artwork",
}
CONTAINER_KINDS = ("caption_box", "speech_balloon", "none")

_DRAWN_LABELS = ("object", "character")
_DRAWN_KINDS = ("character", "person") + _NOT_TEXT_KINDS
_MAX_LISTED = 8    # ids named per group in a collected refusal or a caption warning; the rest are counted


def _usable_frame(f):
    return isinstance(f, dict) and _num(f.get("w")) and _num(f.get("h")) and f["w"] > 0 and f["h"] > 0


def _given_caption(e):
    return next((c for c in (e.get("caption"), e.get("desc")) if isinstance(c, str) and c.strip()), None)


def _drawn(e):
    if e.get("label") in MOSS_LABELS:
        return e["label"] in _DRAWN_LABELS
    return e.get("kind") in _DRAWN_KINDS


def normalize_elements(els):
    """(elements, repairs): what the record itself decides, repaired (the twin's normalize is held to the same
    vectors).
    frame_inherited: an element with no usable frame, where every framed element shares ONE frame size, is on
    that frame. content_wrapped: a string (or list of strings) `content` is read as {"text": ...}.
    caption_from_content: an element with no caption whose `content` holds a non-empty `caption` (or `desc`)
    string has that string as its caption (a real run wrote all 18
    descriptions there, and all 18 went to MOSS as "An element of the composition."). Checked before
    caption_from_text, so a drawn element's own description wins over the words found inside it.
    caption_from_text: a DRAWN element (label object/character, kind character/person, or a picture kind) with
    text and no caption is drawn from that text. The input is not modified."""
    frames = [e["frame"] for e in els if isinstance(e, dict) and _usable_frame(e.get("frame"))]
    sizes = {(float(f["w"]), float(f["h"])) for f in frames}
    shared = frames[0] if len(sizes) == 1 else None
    rep = {"frame_inherited": [], "content_wrapped": [], "caption_from_content": [], "caption_from_text": []}
    out = []
    for e in els:
        if not isinstance(e, dict):
            out.append(e)
            continue
        e = dict(e)
        c = e.get("content")
        if isinstance(c, str):
            e["content"] = {"text": c}
            rep["content_wrapped"].append(e.get("id"))
        elif isinstance(c, list) and c and all(isinstance(x, str) for x in c):
            e["content"] = {"text": "\n".join(c)}
            rep["content_wrapped"].append(e.get("id"))
        if shared is not None and not _usable_frame(e.get("frame")):
            e["frame"] = shared
            rep["frame_inherited"].append(e.get("id"))
        c = e.get("content")
        if isinstance(c, dict) and _given_caption(e) is None:
            cc = _given_caption(c)
            if cc is not None:
                e["caption"] = cc.strip()
                rep["caption_from_content"].append(e.get("id"))
        t = c.get("text") if isinstance(c, dict) else None
        if _drawn(e) and isinstance(t, str) and t.strip() and _given_caption(e) is None:
            e["caption"] = t.strip()
            rep["caption_from_text"].append(e.get("id"))
        out.append(e)
    return out, rep


def _join_problems(problems):
    """One defect: its own message. Several: all of them, numbered; elements sharing a defect are counted
    together with the first one's message as the example."""
    order, groups = [], {}
    for kind, eid, msg in problems:
        if kind not in groups:
            groups[kind] = []
            order.append(kind)
        groups[kind].append((eid, msg))
    lines = []
    for kind in order:
        g = groups[kind]
        if len(g) == 1:
            lines.append(g[0][1])
        else:
            ids = [json.dumps(i) for i, _ in g[1:]]
            named, more = ids[:_MAX_LISTED], ids[_MAX_LISTED:]
            lines.append(f"{len(g)} elements share one defect — {g[0][1]}; the same holds for {', '.join(named)}"
                         + (f" and {len(more)} more" if more else ""))
    if len(lines) == 1:
        return lines[0]
    return (f"{len(lines)} separate things to fix, all listed here so that one corrected call can pass: "
            + "; ".join(f"({i}) {m}" for i, m in enumerate(lines, 1)))


def caption_warnings(drawn):
    """One warning naming, by kind, the drawn elements that went out with a generic caption."""
    if not drawn:
        return []
    by = {}
    for e in drawn:
        by.setdefault(e.get("kind") or "element", []).append(json.dumps(e.get("id")))
    parts = []
    for kind, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
        named, more = ids[:_MAX_LISTED], ids[_MAX_LISTED:]
        parts.append(f"{len(ids)} {kind} ({', '.join(named)}" + (f" and {len(more)} more" if more else "") + ")")
    return [f"{len(drawn)} drawn element(s) have no 'caption', so MOSS was told only a generic line for their kind "
            f"and will draw anything there: {'; '.join(parts)}. Put what each box LOOKS like in its 'caption' member, "
            f"or leave out the elements that are not meant to be drawn."]


_AGGREGATING_PARENTS = ("table", "row")


def nested_warnings(els):
    """One warning naming, by kind, the elements under a parent that would have been
    DRAWN (a drawn kind, a caption, or a bubble) but are not placed: only top-level elements become MOSS boxes, and
    a child's own caption or text is not sent unless its parent is a table/row (whose text is the cells'). A comic
    record or page template that nests figures and bubbles under their panel loses them all, and before this only
    `nested_not_placed` (a bare count) said so. Registered: TR-LAYOUT-NEST-01."""
    by_id = {e.get("id"): e for e in els if isinstance(e, dict)}
    lost = []
    for e in els:
        if not isinstance(e, dict) or e.get("parent") is None or e.get("kind") == "mask":
            continue
        par = by_id.get(e.get("parent")) or {}
        if par.get("kind") in _AGGREGATING_PARENTS:
            continue
        if _drawn(e) or _given_caption(e) is not None or e.get("kind") == "bubble":
            lost.append(e)
    if not lost:
        return []
    by = {}
    for e in lost:
        by.setdefault(e.get("kind") or "element", []).append(json.dumps(e.get("id")))
    parts = []
    for kind, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
        named, more = ids[:_MAX_LISTED], ids[_MAX_LISTED:]
        parts.append(f"{len(ids)} {kind} ({', '.join(named)}" + (f" and {len(more)} more" if more else "") + ")")
    return [f"{len(lost)} element(s) under a parent were NOT placed and not sent to MOSS: only top-level elements "
            f"become boxes, and a child's own caption or text is sent only under a table: {'; '.join(parts)}. If they "
            f"are meant to be drawn at their own boxes, set their 'parent' to null (a box inside a panel is inside it "
            f"by geometry already)."]


def moss_label(el, rec=None):
    """object | character | text. An explicit `label` member wins; `kind` character/person is a
    character; an element with text that is not a picture is text; anything else is an object."""
    lab = el.get("label")
    if lab in MOSS_LABELS:
        return lab
    if el.get("kind") in ("character", "person"):
        return "character"
    if _element_text(rec, el) and el.get("kind") not in _NOT_TEXT_KINDS:
        return "text"
    return "object"


def _element_text(rec, el):
    c = el.get("content")
    t = c.get("text") if isinstance(c, dict) else None
    if isinstance(t, str) and t.strip():
        return t
    if rec is not None and el.get("kind") == "table":
        rows = children(rec, el["id"])
        lines = [" | ".join((c["content"].get("text") or "") for c in children(rec, r["id"])) for r in rows]
        lines = [l for l in lines if l.strip(" |")]
        if lines:
            return "\n".join(lines)
    return None


# text fit: capacity model, and the estimated glyph size below which MOSS stopped honouring a text box
# (measured: in its box at 40/25/17/11 px and at 10 px on 6 page renders; drawn legibly ACROSS the page at 7 and
# 5 px; 8-9 px unmeasured, warned). The twin holds the same constants.
_CHAR_EM = 0.5
_LINE_EM = 1.2
MIN_GLYPH_PX = 10


def text_fit_px(text, w, h):
    """The largest glyph height, in whole render pixels, at which `text` fits a w x h px box: every
    hard line kept, each wrapped at w / (0.5 g) characters, lines 1.2 g apart. 0 when not even 1 px
    fits. A capacity estimate, not typography; held to test/fixtures/moss_layout_1122/text_fit.json."""
    import math
    lens = [len(l) for l in text.split("\n")]

    def fits(g):
        cpl = math.floor(w / (_CHAR_EM * g))
        return cpl >= 1 and sum(max(1, -(-n // cpl)) for n in lens) * _LINE_EM * g <= h

    lo, hi = 0, max(0, int(h))
    while lo < hi:
        m = (lo + hi + 1) // 2
        if fits(m):
            lo = m
        else:
            hi = m - 1
    return lo


def fit_warnings(fits):
    return [f"text element {f['id']!r} ({f['chars']} characters) fits its {f['box'][0]}x{f['box'][1]} px box only at about "
            f"{f['fit_px']} px glyphs. Measured: MOSS does not shrink text that far; it keeps the text legible and "
            f"lets it spill out of the box (below about {MIN_GLYPH_PX} px). Enlarge the box, shorten the text, or render larger."
            for f in fits if f["fit_px"] < MIN_GLYPH_PX]


def _floor9(v):
    import math
    return math.floor(round(v, 9))


def _ceil9(v):
    import math
    return math.ceil(round(v, 9))


def to_moss_layout(rec, caption, width, height, *, ids=None, kinds=None, tol=0.005):
    """(prompt, info): the record as MOSS-Image's model-facing layout prompt for a width x height
    render. `caption` is the whole-image description (the layout's summary). Elements: the top-level
    ones (parent null) in record order, without `mask`s, or exactly `ids`; `kinds` narrows further.
    Each element's box is scaled from its own frame to the canvas (frame.space px or pt: only the
    ratio is used, so no dpi is needed). Per element, an appearance description is read from a
    `caption` (or `desc`) member; without one a generic line for its kind is used and the id is
    listed in info["derived_captions"]. A `skeleton` element (a figure given as keypoints, skeleton.py) is first
    expanded into a character box and one object box per named part ('<id>.<part>'); info["skeletons"] gives each
    one's derived boxes and pose sentence, info["skeleton_warnings"] the proportions a body does not have. A `pointer`
    element (a part turning about a pivot, pointer.py) is then expanded into two end boxes ('<id>.pivot', '<id>.tip')
    or, with form "slanted", one box; info["pointers"] and info["pointer_warnings"] report them. With
    `ids`, name the part ids too: a skeleton's own id selects the figure's box alone. The record is then passed through normalize_elements (what it
    repaired is info["repairs"]). A text element may carry `container` (caption_box | speech_balloon | none,
    measured): its fixed phrase (CONTAINERS) is the caption, or comes before the element's own caption
    joined by "; "; not a derived caption; info["containers"] maps id to kind. An unknown kind, or `container` on an
    element that is not text, is a defect. Raises ValueError rather than clip a box that leaves the canvas by more
    than `tol` of it or drop an element silently; the message names EVERY defect found, not the first."""
    problems = []
    if not (isinstance(caption, str) and caption.strip()):
        problems.append(("caption", None, "the layout needs a whole-image caption (MOSS's summary.caption)"))
    dims_ok = True
    for name, v in (("width", width), ("height", height)):
        if not (type(v) is int and v > 0 and v % 16 == 0):
            dims_ok = False
            problems.append((("dim", name), None, f"{name} must be a positive integer multiple of 16 (MOSS-Image), got {v!r}"))
    # a `skeleton` element (a figure as keypoints) becomes a character box plus one box per
    # named body part, all derived from the same joints (skeleton.py), before anything else reads the elements
    raw, skel = _skeleton.expand(rec["elements"] if isinstance(rec, dict) else list(rec))
    problems += [(("skeleton", i), None, msg) for i, msg in enumerate(skel["problems"])]
    # a `pointer` (a part turning about a pivot) becomes two end boxes, or one
    # slanted box with form "slanted" (pointer.py)
    raw, ptr = _pointer.expand(raw)
    problems += [(("pointer", i), None, msg) for i, msg in enumerate(ptr["problems"])]
    els, repairs = normalize_elements(raw)
    chosen = []
    if ids is not None:
        known = {e["id"]: e for e in els}
        missing = [i for i in ids if i not in known]
        if missing:
            problems.append(("record", None, f"no element with id {missing}"))
        else:
            chosen = [known[i] for i in ids]
    else:
        chosen = [e for e in els if isinstance(e, dict) and e.get("parent") is None and e.get("kind") != "mask"]
    if kinds is not None:
        chosen = [e for e in chosen if e.get("kind") in kinds]
    if not chosen and not any(k == "record" for k, _, _ in problems):
        problems.append(("record", None, "the layout has no elements to place"))
    full = {"elements": els}
    items, derived, drawn, scaled, clamped, fits, containers = [], [], [], set(), [], [], {}
    for e in chosen:
        eid = e.get("id")
        c = e.get("content")
        if not (c is None or isinstance(c, dict)):
            problems.append(("content", eid, f"element {eid!r}: 'content' must be an object such as {{\"text\": \"...\"}} or {{}} "
                             f"(crane-element/1), got {type(c).__name__}"))
            continue
        if not _usable_frame(e.get("frame")):
            problems.append(("frame", eid, f"element {eid!r}: its frame has no w/h, so its box cannot be placed"))
            continue
        bb = e.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4 and all(_num(v) for v in bb)):
            problems.append(("bbox", eid, f"element {eid!r} has no bbox [x0, y0, x1, y1]"))
            continue
        label = moss_label(e, full)
        txt = _element_text(full, e) if label == "text" else None
        if label == "text" and not txt:
            problems.append(("no_text", eid, f"element {eid!r} is labelled text but has no content.text to render"))
            continue
        cont = e.get("container")
        if cont is not None and label != "text":
            problems.append(("container_not_text", eid, f"element {json.dumps(eid)}: 'container' says what holds a TEXT "
                             f"element's words; this element is not text"))
            continue
        if cont is not None and not (isinstance(cont, str) and cont in CONTAINER_KINDS):
            problems.append(("container_unknown", eid, f"element {json.dumps(eid)}: container {json.dumps(cont, ensure_ascii=False)} "
                             f"is not a text container this compiler knows ({', '.join(CONTAINER_KINDS)})"))
            continue
        if not dims_ok:
            continue
        fw, fh = e["frame"]["w"], e["frame"]["h"]
        sx, sy = width / fw, height / fh
        x0, y0, x1, y1 = bb
        box = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
        if box[0] < -tol * width or box[1] < -tol * height:
            problems.append(("outside", eid, f"element {eid!r} starts outside the {width}x{height} canvas ({box})"))
            continue
        if box[2] > width * (1 + tol) or box[3] > height * (1 + tol):
            problems.append(("outside", eid, f"element {eid!r} ends outside the {width}x{height} canvas ({box})"))
            continue
        nb = [max(0.0, box[0]), max(0.0, box[1]), min(float(width), box[2]), min(float(height), box[3])]
        x0, y0, x1, y1 = nb
        out = [_floor9(y0) - height // 2, _floor9(x0) - width // 2, _ceil9(y1) - height // 2, _ceil9(x1) - width // 2]
        if not (out[0] < out[2] and out[1] < out[3]):
            problems.append(("no_area", eid, f"element {eid!r} has no area on the {width}x{height} canvas"))
            continue
        if (fw, fh) != (width, height):
            scaled.add((fw, fh))
        if nb != box:
            clamped.append(eid)
        cap = _given_caption(e)
        if cont is not None:
            cap = CONTAINERS[cont] + ("; " + cap.strip() if cap is not None else "")
            containers[eid] = cont
        elif cap is None:
            cap = _KIND_CAPTION.get(e.get("kind"), "An element of the composition.")
            derived.append(eid)
            if label != "text":
                drawn.append(e)
        item = {"label": label, "caption": cap.strip()}
        if label == "text":
            item["text"] = txt
            bw, bh = out[3] - out[1], out[2] - out[0]
            fits.append({"id": eid, "chars": len(txt), "box": [bw, bh], "fit_px": text_fit_px(txt, bw, bh)})
        for key in ("tags", "palette"):
            v = e.get(key)
            if isinstance(v, list) and v and all(isinstance(s, str) and s.strip() for s in v):
                item[key] = v
        item["bbox"] = out
        items.append(item)
    if problems:
        raise ValueError(_join_problems(problems))
    layout = {"summary": {"caption": caption.strip()}, "items": items,
              "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
    prompt = json.dumps(layout, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    info = {"items": len(items), "labels": {l: sum(1 for i in items if i["label"] == l) for l in MOSS_LABELS},
            "canvas": [width, height], "scaled_from": [list(t) for t in sorted(scaled)], "clamped": clamped,
            "derived_captions": derived,
            "nested_not_placed": 0 if ids is not None else sum(1 for e in els if e.get("parent") is not None),
            "text_fit": fits, "warnings": fit_warnings(fits), "caption_warnings": caption_warnings(drawn),
            "nested_warnings": [] if ids is not None else nested_warnings(els),
            "repairs": repairs,
            "skeletons": skel["skeletons"], "skeleton_warnings": skel["warnings"], "pointers": ptr["pointers"], "pointer_warnings": ptr["warnings"], "containers": containers}
    return prompt, info


# ---------- after the render: did each text item land in its box? ----------
#
# The pre-render fit check above is capacity only. Measured on a real page layout: the weapons table
# FITTED its box at 18 px glyphs and still spread across the page width in both seeds, so no pre-render estimate
# could have caught it. Re-reading the render with transcribe_page and asking where the asked words actually are
# did: the table's words-in-box share was 0.24 / 0.57 (layout seeds) against 1.00 / 1.00 (prose seeds), while the
# body text read 0.94-0.97 in its box on all four. This covers TEXT items only: transcribe_page's OCR can find
# words, not foxes; an object/character item needs a vision check of its own crop.

IN_BOX_MIN = 0.8      # share of the asked words read inside the asked box (+ margin) to count as placed
READ_MIN = 0.5        # below this share read ANYWHERE, the text is unreadable or absent, not misplaced


def _words(s):
    import re
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 1]


def text_adherence(prompt, reread, margin=0.03):
    """For each text item of a compiled MOSS layout `prompt` (the JSON string or dict that was sent), the
    share of its words that a re-read of the render (`reread`: transcribe_page's result or its record, in
    the render's own pixels) found inside the item's box, widened by `margin` of the canvas, and anywhere
    on the page. verdict: placed (>= IN_BOX_MIN in the box) | spilled (readable elsewhere) | unread (the
    OCR found under READ_MIN of the words anywhere: illegible, or never drawn). Only the asked words are
    counted, so a page's other text cannot inflate a box's share."""
    lay = json.loads(prompt) if isinstance(prompt, str) else prompt
    rec = reread.get("record", reread)
    els = rec["elements"]
    fr = els[0]["frame"] if els else {"w": 0, "h": 0}
    W, H = fr["w"], fr["h"]
    leaves = [e for e in els if e.get("parent") is not None and ((e.get("content") or {}).get("text") or "").strip()]
    every = set(_words(" ".join(e["content"]["text"] for e in leaves)))
    out = []
    for k, it in enumerate(lay["items"]):
        if it.get("label") != "text" or not it.get("text"):
            continue
        y0, x0, y1, x1 = it["bbox"]
        bx = [x0 + W // 2 - margin * W, y0 + H // 2 - margin * H, x1 + W // 2 + margin * W, y1 + H // 2 + margin * H]
        inb = set()
        for e in leaves:
            ex0, ey0, ex1, ey1 = e["bbox"]
            cx, cy = (ex0 + ex1) / 2, (ey0 + ey1) / 2
            if bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]:
                inb.update(_words(e["content"]["text"]))
        want = _words(it["text"])
        if not want:
            continue
        in_box = round(sum(w in inb for w in want) / len(want), 3)
        anywhere = round(sum(w in every for w in want) / len(want), 3)
        verdict = "placed" if in_box >= IN_BOX_MIN else ("spilled" if anywhere >= READ_MIN else "unread")
        out.append({"item": k, "text_start": it["text"][:40], "in_box": in_box, "anywhere": anywhere, "verdict": verdict})
    return out
