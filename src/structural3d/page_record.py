"""crane-element/1 — the shared spatial element record.

ONE minimal, crane-native JSON shape for "something at a place on an image or page", used as the
exchange form between tools. It is a thin shared record, not a plane, a capability or a detector:
every producer (PDF text layer, Florence-2, tesseract / PP-OCRv6, a classical figure detector, a
future layout model or grid detector) keeps doing its own work and writes this shape at its edge.

Stdlib only, so it runs where numpy is not installed:

    from structural3d import page_record as pr

A record:

    {"schema": "crane-element/1", "elements": [element, ...]}

An element:

    id        str, unique in the record
    kind      str, open vocabulary. In use: text heading paragraph table row cell figure furniture
              caption mask. Meant for later: panel bubble measure (none of these need a new field).
    bbox      [x0, y0, x1, y1] in frame.space, x0 <= x1, y0 <= y1
    polygon   optional [[x, y], ...] (>= 3 points, inside bbox) for shaped elements
    frame     {image, w, h, space, dpi?}. REQUIRED, and `space` is REQUIRED on it. The five shapes
              that came before this record differ exactly here (PDF points / page pixels / tile-
              normalised quads / ...), so no consumer may assume a space.
    content   {text?: str, path?: str}. May be empty for a container (a table, a row).
    order     int >= 0, position in the record's reading sequence (unique among elements that have
              one), or null when the element is outside the reading flow (page furniture, ornament).
              A grid needs nothing more: a row's index is its rank by `order` among its siblings,
              and so is a cell's column.
    parent    id of the element this one is part of (a cell's row, a row's table, a paragraph's
              section heading), or null. Geometric containment is NOT implied.
    evidence  {grade: observed|derived|inferred, source?: str, ...}, the evidence envelope.
              The grade is the WEAKEST of what the element claims: a PDF text-layer box grouped
              into a "paragraph" by a rule is `inferred`, because the kind is a judgment.
              Non-promotion (NON_PROMOTION below): a clean rebuild never upgrades a grade.

Extra members are allowed and preserved: validate() ignores keys it does not know. A producer
that has more to say (`src_kind`, `ink_fill`, a future `pose` or `depth`) adds a member without a
schema change. A breaking change bumps the schema string.

Coordinate spaces (`frame.space`). Both are origin top-left, x to the right, y DOWN, which is what
PIL and PyMuPDF already use. A raw PDF content-stream coordinate (origin bottom-left) is not
either of these and must be flipped before it enters a record.
    px   pixels of the raster named by frame.image. frame.w/h is its pixel size. frame.dpi is the
         raster's resolution, if known.
    pt   PDF points (1/72 in) of the page named by frame.image. frame.w/h is the page size in pt.
Normalised (0-1) coordinates are a view, not a storage space: bbox_norm() computes them, and the
Florence-2 adapter de-normalises at the edge, because a normalised number means nothing without
knowing what it is a fraction OF (Florence's quads are fractions of the TILE, not the page).
Converting px <-> pt needs a dpi. to_space() raises when it has none; it never guesses 72 or 300.

What is here: the shape (element/frame/record, validate/check), coordinate conversion, adapters
from the representations that existed when it was written, readable() text with positioned
placeholders, to_svg() (the record -> SVG serializer, four styles: outline / mask / content /
raster; any resvg rasterises it; this module draws no pixels itself), translate()
(move elements and their descendants: the re-layout operation), and match(), an IoU comparison
for rebuild-and-diff. A page transcriber (layout model -> regions -> PP-OCRv6 lines) is one producer that
returns this record inline.
What is not here: any detector, any 3D/perspective field, a PAGE-XML exporter (a possible follow-up).
"""

import difflib
import json
import re

SCHEMA = "crane-element/1"
SPACES = {
    "px": "raster pixels of frame.image; origin top-left, y down",
    "pt": "PDF points (1/72 in) of the page frame.image; origin top-left, y down",
}
GRADES = ("observed", "derived", "inferred")
NON_PROMOTION = (
    "a clean render-back or re-detection measures consistency, not truth; it never upgrades an "
    "element's grade (inferred stays inferred)"
)


# ---------- construction ----------

def frame(image, w, h, space, dpi=None):
    f = {"image": image, "w": w, "h": h, "space": space}
    if dpi is not None:
        f["dpi"] = dpi
    return f


def element(id, kind, bbox, frame, grade, *, source=None, text=None, path=None, order=None,
            parent=None, polygon=None, **extra):
    content = {}
    if text is not None:
        content["text"] = text
    if path is not None:
        content["path"] = path
    evidence = {"grade": grade}
    if source is not None:
        evidence["source"] = source
    el = {"id": id, "kind": kind, "bbox": list(bbox), "frame": dict(frame), "content": content,
          "order": order, "parent": parent, "evidence": evidence}
    if polygon is not None:
        el["polygon"] = [list(p) for p in polygon]
    el.update(extra)
    return el


def record(elements):
    return {"schema": SCHEMA, "elements": list(elements)}


# ---------- validation ----------

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate(rec, tol=0.005):
    """Problems as a list of strings; [] means valid. Unknown members are ignored on purpose.
    `tol` is the share of the frame a box may overhang it before that counts as a problem."""
    probs = []
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        return [f"schema is not {SCHEMA!r}"]
    els = rec.get("elements")
    if not isinstance(els, list):
        return ["elements is not a list"]
    ids, orders = {}, {}
    for i, e in enumerate(els):
        where = f"elements[{i}]"
        if not isinstance(e, dict):
            probs.append(f"{where} is not an object")
            continue
        eid = e.get("id")
        if not isinstance(eid, str) or not eid:
            probs.append(f"{where}: id missing")
        elif eid in ids:
            probs.append(f"{where}: duplicate id {eid!r}")
        else:
            ids[eid] = e
        where = f"{eid or where}"
        if not isinstance(e.get("kind"), str) or not e.get("kind"):
            probs.append(f"{where}: kind missing")
        f = e.get("frame")
        if not isinstance(f, dict):
            probs.append(f"{where}: frame missing")
            f = {}
        sp = f.get("space")
        if sp not in SPACES:
            probs.append(f"{where}: frame.space {sp!r} is not one of {sorted(SPACES)}")
        W, H = f.get("w"), f.get("h")
        if not (_num(W) and _num(H) and W > 0 and H > 0):
            probs.append(f"{where}: frame.w/h must be positive numbers")
            W = H = None
        if not isinstance(f.get("image"), str) or not f.get("image"):
            probs.append(f"{where}: frame.image missing")
        if "dpi" in f and not (_num(f["dpi"]) and f["dpi"] > 0):
            probs.append(f"{where}: frame.dpi must be a positive number")
        b = e.get("bbox")
        if not (isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b)):
            probs.append(f"{where}: bbox must be [x0, y0, x1, y1]")
            b = None
        elif b[0] > b[2] or b[1] > b[3]:
            probs.append(f"{where}: bbox has x0 > x1 or y0 > y1")
        elif W is not None:
            mx, my = tol * W, tol * H
            if b[0] < -mx or b[1] < -my or b[2] > W + mx or b[3] > H + my:
                probs.append(f"{where}: bbox {b} lies outside the {W}x{H} {sp} frame")
        poly = e.get("polygon")
        if poly is not None:
            if not (isinstance(poly, list) and len(poly) >= 3
                    and all(isinstance(p, list) and len(p) == 2 and all(_num(v) for v in p) for p in poly)):
                probs.append(f"{where}: polygon must be >= 3 [x, y] points")
            elif b is not None and not all(b[0] - 1e-6 <= x <= b[2] + 1e-6 and b[1] - 1e-6 <= y <= b[3] + 1e-6
                                           for x, y in poly):
                probs.append(f"{where}: polygon leaves its bbox")
        c = e.get("content")
        if not isinstance(c, dict):
            probs.append(f"{where}: content must be an object")
        else:
            for k in ("text", "path"):
                if k in c and not isinstance(c[k], str):
                    probs.append(f"{where}: content.{k} must be a string")
        o = e.get("order", "absent")
        if o == "absent":
            probs.append(f"{where}: order missing (use null for outside the reading flow)")
        elif o is not None:
            if not (isinstance(o, int) and not isinstance(o, bool) and o >= 0):
                probs.append(f"{where}: order must be an int >= 0 or null")
            elif o in orders:
                probs.append(f"{where}: order {o} repeats {orders[o]!r}")
            else:
                orders[o] = eid
        if "parent" not in e:
            probs.append(f"{where}: parent missing (use null)")
        ev = e.get("evidence")
        if not isinstance(ev, dict) or ev.get("grade") not in GRADES:
            probs.append(f"{where}: evidence.grade must be one of {list(GRADES)}")
    for eid, e in ids.items():
        seen, p = {eid}, e.get("parent")
        while p is not None:
            if p not in ids:
                probs.append(f"{eid}: parent {p!r} is not in the record")
                break
            if p in seen:
                probs.append(f"{eid}: parent chain loops")
                break
            seen.add(p)
            p = ids[p].get("parent")
    return probs


def check(rec):
    probs = validate(rec)
    if probs:
        raise ValueError(f"{len(probs)} problem(s): " + "; ".join(probs[:10]))
    return rec


# ---------- coordinates ----------

def bbox_norm(el, ndigits=4):
    f, (x0, y0, x1, y1) = el["frame"], el["bbox"]
    return [round(x0 / f["w"], ndigits), round(y0 / f["h"], ndigits),
            round(x1 / f["w"], ndigits), round(y1 / f["h"], ndigits)]


def to_space(rec_or_el, space, dpi=None, image=None):
    """Copy of an element or record with geometry in `space`. px <-> pt needs a dpi, from the
    argument or frame.dpi; with neither it raises rather than assume one."""
    if "elements" in rec_or_el:
        return dict(rec_or_el, elements=[to_space(e, space, dpi, image) for e in rec_or_el["elements"]])
    el = json.loads(json.dumps(rec_or_el))
    f = el["frame"]
    if space not in SPACES:
        raise ValueError(f"unknown space {space!r}")
    if f["space"] == space:
        if image is not None:
            f["image"] = image
        return el
    d = dpi or f.get("dpi")
    if not d:
        raise ValueError(f"{el['id']}: converting {f['space']} -> {space} needs a dpi; the frame has none")
    k = d / 72.0 if space == "px" else 72.0 / d
    el["bbox"] = [v * k for v in el["bbox"]]
    if "polygon" in el:
        el["polygon"] = [[x * k, y * k] for x, y in el["polygon"]]
    f.update(space=space, w=f["w"] * k, h=f["h"] * k, dpi=d)
    if image is not None:
        f["image"] = image
    return el


# ---------- adapters from the representations in use when this was written ----------

_FLORENCE_TOKENS = re.compile(r"<loc_\d+>|</?s>")


def from_florence(quads, frame_, tile=None, source="florence2 ocr_with_region", start=0, prefix="f"):
    """Florence-2 `ocr_with_region` output ([{label, box: 8 floats}], each quad a fraction of the
    INPUT image) -> text elements in `frame_` (space px). `tile` = [x0, y0, x1, y1] of the input in
    page px when the input was a crop; None when it was the whole frame. Raw <loc_N>/</s> tokens are
    stripped (they leaked into a real delivery). A box whose label is empty after stripping is
    kept, with no text and `label_empty: true`, not dropped (0 of 70 on a real page)."""
    if frame_["space"] != "px":
        raise ValueError("Florence quads are pixel fractions: give a px frame")
    tx0, ty0, tx1, ty1 = tile or (0, 0, frame_["w"], frame_["h"])
    tw, th = tx1 - tx0, ty1 - ty0
    out = []
    for q in quads:
        text = _FLORENCE_TOKENS.sub("", q.get("label", "")).strip()
        xs, ys = q["box"][0::2], q["box"][1::2]
        poly = [[round(tx0 + x * tw, 1), round(ty0 + y * th, 1)] for x, y in zip(xs, ys)]
        bb = [min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)]
        i = start + len(out)
        extra = {} if text else {"label_empty": True}
        out.append(element(f"{prefix}{i}", "text", bb, frame_, "inferred", source=source, text=text or None,
                           order=i, parent=None, **extra))
    return out


def from_reference(ref, image, source="reference page_record.build"):
    """A reference page record (an earlier `page_record.py` of a transcription harness:
    {page: {width, height}, regions: [{id, kind, bbox px, order, text?, rows?, ...}]}) -> a record.
    Tables become table -> row -> cell elements; orders are renumbered so every element has a
    unique place in the reading sequence. Furniture keeps the reference's order (it numbered it)."""
    W, H = ref["page"]["width"], ref["page"]["height"]
    fr = frame(image, W, H, "px")
    els, n = [], 0
    for r in sorted(ref["regions"], key=lambda r: r["order"]):
        kind = r["kind"]
        extra = {k: r[k] for k in ("ink_fill", "text_inside") if k in r}
        text = r.get("text") if kind in ("text", "furniture") else None
        els.append(element(r["id"], kind, r["bbox"], fr, "inferred", source=f"{source}:{kind}",
                           text=text, order=n, parent=None, **extra))
        n += 1
        for ri, row in enumerate(r.get("rows") or []):
            rid = f"{r['id']}.row{ri}"
            bb = [min(c["bbox"][0] for c in row), min(c["bbox"][1] for c in row),
                  max(c["bbox"][2] for c in row), max(c["bbox"][3] for c in row)]
            els.append(element(rid, "row", bb, fr, "inferred", source=f"{source}:table", order=n, parent=r["id"]))
            n += 1
            for ci, c in enumerate(row):
                els.append(element(f"{rid}.c{ci}", "cell", c["bbox"], fr, "inferred", source=f"{source}:table",
                                   text=c["text"], order=n, parent=rid))
                n += 1
    return record(els)


_LB_KIND = {"footer": "furniture", "header": "furniture"}


def from_lb(lb, image, source="lb/extract.py"):
    """An L-B/L-C `pNNN.elements.json` ({page, size: [w_pt, h_pt], elements: [{id, kind, bbox pt,
    text, parent, reading_index, produced_by, confidence, ...}]}) -> a record in pt.
    Grade: `derived` only for a figure read from a PDF image xobject (a structural read); every
    other element is `inferred` because its kind and grouping come from the rule labeller, and on
    a scan its text layer is itself OCR."""
    fr = frame(image, lb["size"][0], lb["size"][1], "pt")
    els = []
    for e in lb["elements"]:
        produced = e.get("produced_by") or source
        grade = "derived" if e["kind"] == "figure" and "image-xobject" in produced else "inferred"
        kind = _LB_KIND.get(e["kind"], e["kind"])
        extra = {"src_kind": e["kind"]} if kind != e["kind"] else {}
        if e.get("level") is not None:
            extra["level"] = e["level"]
        if e.get("confidence") is not None:
            extra["confidence"] = e["confidence"]
        W, H = fr["w"], fr["h"]
        x0, y0, x1, y1 = e["bbox"]
        bb = [min(max(x0, 0), W), min(max(y0, 0), H), min(max(x1, 0), W), min(max(y1, 0), H)]
        if bb != list(e["bbox"]):  # a bleed / facing-page image xobject: clip, keep the original
            extra["bbox_unclipped"] = list(e["bbox"])
        els.append(element(e["id"], kind, bb, fr, grade, source=produced, text=e.get("text") or None,
                           order=e.get("reading_index"), parent=e.get("parent"), **extra))
    return record(els)


_LAYOUT_KIND = {"figure/illustration": "figure", "page furniture": "furniture",
                "table or definition list": "table"}


def from_layout_json(lay, image, w, h, source=None):
    """A code runner's `pNNN.layout.json` ({page, producer, regions: [{id, type, bbox px,
    reading_order, label}]}) -> a record. That file names no image size, so the caller must give
    w/h (the pixel frame was implicit there). `label` is a short excerpt, not the text, so it is
    kept as a `label` member and never as content.text."""
    fr = frame(image, w, h, "px")
    src = source or f"code-runner layout.json ({lay.get('producer', '?')})"
    els = []
    for r in lay["regions"]:
        kind = _LAYOUT_KIND.get(r["type"], r["type"])
        extra = {"src_kind": r["type"]} if kind != r["type"] else {}
        if r.get("label"):
            extra["label"] = r["label"]
        ro = r.get("reading_order")
        els.append(element(r["id"], kind, r["bbox"], fr, "inferred", source=src,
                           order=ro if isinstance(ro, int) else None, parent=None, **extra))
    return record(els)


def from_ocr_blocks(blocks, image, w, h, source="code-runner OCR assembly", prefix="b"):
    """A delivered OCR `.json` (a list of {text, bbox px, type} plus {type: table, rows, bbox})
    -> a record. Its `type` is carried as the producer gave it, mapped only in name
    (illustration -> figure, src_kind kept). In one real delivery 31 of those "illustrations" were table
    numbers; the adapter does not repair that, it only stops it hiding."""
    fr = frame(image, w, h, "px")
    els = []
    for i, b in enumerate(blocks):
        t = b.get("type", "text")
        kind = {"illustration": "figure", "paragraph": "text"}.get(t, t)
        extra = {"src_kind": t} if kind != t else {}
        eid = f"{prefix}{i}"
        if t == "table":
            # its rows carry text but no box of their own; they stay a member rather than become
            # row elements with an invented geometry
            rows = [[str(c) for c in (r if isinstance(r, list) else [r])] for r in (b.get("rows") or [])]
            els.append(element(eid, "table", b["bbox"], fr, "inferred", source=source, order=len(els),
                               parent=None, rows_text=rows))
        else:
            els.append(element(eid, kind, b["bbox"], fr, "inferred", source=source, text=b.get("text"),
                               order=len(els), parent=None, **extra))
    return record(els)


# ---------- consumers ----------

def children(rec, parent_id):
    return sorted((e for e in rec["elements"] if e.get("parent") == parent_id and e.get("order") is not None),
                  key=lambda e: e["order"])


def describe(el):
    """'x 264–1248, y 208–3048 of 2514×3300 px — left, full height' (thirds of the frame)."""
    f, (x0, y0, x1, y1) = el["frame"], el["bbox"]
    W, H = f["w"], f["h"]
    if (x1 - x0) > 0.75 * W:
        horiz = "full width"
    else:
        cx = (x0 + x1) / 2
        horiz = "left" if cx < W / 3 else "right" if cx > 2 * W / 3 else "centre"
    if (y1 - y0) > 0.75 * H:
        vert = "full height"
    else:
        cy = (y0 + y1) / 2
        vert = "top" if cy < H / 3 else "bottom" if cy > 2 * H / 3 else "middle"
    fmt = (lambda v: f"{v:.0f}") if f["space"] == "px" else (lambda v: f"{v:.1f}")
    return (f"x {fmt(x0)}–{fmt(x1)}, y {fmt(y0)}–{fmt(y1)} of {fmt(W)}×{fmt(H)} {f['space']} — "
            f"{horiz}, {vert}")


def readable(rec):
    """Plain text in reading order in which a non-text element is never a bare "[illustration]":
    it says what it is and where. Tables print their rows (cells joined by ' | ')."""
    els = rec["elements"]
    top = sorted((e for e in els if e.get("parent") is None and e.get("order") is not None), key=lambda e: e["order"])
    off = [e for e in els if e.get("parent") is None and e.get("order") is None]
    out = []
    for e in top + off:
        txt = e["content"].get("text")
        if e["kind"] == "table":
            rows = children(rec, e["id"])
            lines = [" | ".join(c["content"].get("text", "") for c in children(rec, r["id"])) for r in rows]
            if not rows:  # a producer that gave row text without row boxes (from_ocr_blocks)
                lines = [" | ".join(r) for r in e.get("rows_text", [])]
            out.append(f"\n[table {e['id']}: {describe(e)}; {len(lines)} rows]")
            out.extend(lines)
            out.append(f"[end table {e['id']}]\n")
        elif e["kind"] == "furniture":
            out.append(f"[page furniture: {txt or describe(e)}]")
        elif txt and e["kind"] not in ("figure", "mask"):
            out.append(txt)
        else:
            inner = e.get("text_inside")
            more = f"; marks inside: {' / '.join(inner)}" if inner else ""
            out.append(f"\n[{e['kind']} {e['id']}: {describe(e)}{more}]\n")
    return "\n".join(out)


_SVG_STROKE = {"figure": "#d62728", "table": "#1f77b4", "row": "#9ecae1", "cell": "#6baed6",
               "furniture": "#7f7f7f", "mask": "#2ca02c"}


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


STYLES = ("outline", "mask", "content", "raster")


def _leaf_ids(rec):
    parents = {e.get("parent") for e in rec["elements"] if e.get("parent") is not None}
    return {e["id"] for e in rec["elements"] if e["id"] not in parents}


def _shape(e, attrs):
    if "polygon" in e:
        pts = " ".join(f"{x},{y}" for x, y in e["polygon"])
        return f'<polygon points="{pts}" {attrs}/>'
    x0, y0, x1, y1 = e["bbox"]
    return f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" {attrs}/>'


def _raster_from(e, src, W, H):
    """Element e drawn with the source page's pixels from src's box (the same element before an
    operation, or e itself): a nested viewport whose viewBox is the source box, showing the ONE
    embedded page image (#__src). Pure SVG, so this module still draws no pixels itself."""
    sx0, sy0, sx1, sy1 = src["bbox"]
    x0, y0, x1, y1 = e["bbox"]
    sw, sh = max(sx1 - sx0, 1e-6), max(sy1 - sy0, 1e-6)
    return (f'<svg x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" viewBox="{sx0} {sy0} {sw} {sh}" '
            f'preserveAspectRatio="none" overflow="hidden" id="{_esc(e["id"])}" data-kind="{_esc(e["kind"])}">'
            f'<use href="#__src"/></svg>')


def _fitted_text(e, font_family):
    x0, y0, x1, y1 = e["bbox"]
    h = max(y1 - y0, 1e-6)
    return (f'<text x="{x0:.1f}" y="{y1 - 0.22 * h:.1f}" font-family="{_esc(font_family)}" font-size="{0.78 * h:.1f}" '
            f'textLength="{max(x1 - x0, 1):.1f}" lengthAdjust="spacingAndGlyphs" id="{_esc(e["id"])}" '
            f'data-kind="{_esc(e["kind"])}">{_esc(e["content"]["text"])}</text>')


def to_svg(rec, kinds=None, style="outline", stroke=None, *, ids=None, image_href=None, source=None,
           raster_kinds=("figure",), font_family="DejaVu Serif", background=None):
    """The record as SVG in its frame's own units (viewBox = 0 0 w h; px frames give 1 user unit
    = 1 pixel, the convention the ControlNet-prior path measured on 11-07). This is the serializer
    that joins the SEMANTIC layer (this record: what is where, how it was read, how sure) to the
    GEOMETRY/RENDER layer (SVG). Rasterising is NOT done here: hand the string to any resvg. Every drawn element must
    share one frame; mixed frames raise.

    Styles (one serializer, four views; all of them deterministic, so a render can be checked):
      outline  coloured strokes on a transparent page: a review/debug overlay.
      mask     white filled shapes on black: an inpaint/ControlNet prior, or the region a
               `pixel_diff` check confines an edit to. With `source` (the record BEFORE an
               operation), the mask is the union of before and after geometry, i.e. exactly where
               a re-layout is allowed to change pixels.
      content  the page rebuilt from the record: every LEAF element with text becomes a real
               <text> fitted to its box; elements of `raster_kinds` are drawn with the page's own
               pixels (needs `image_href`); nothing else is painted. White background unless
               `background` says otherwise. Raster -> editable vector -> raster (re-OCR it to check).
      raster   re-layout: every drawn element shows the pixels of the SAME id's box in `source`
               (default: itself) at its OWN box now. Edit bboxes in a copy of the record
               (translate()), render with source=the original, and the page is re-composed.
               Sprites/tiles are the same operation: a cell record over a sheet, re-placed.
    `ids` / `kinds` filter what is drawn. `image_href` is a data: URI or a path the renderer is
    allowed to resolve (a renderer that inlines local paths it may read). An optional `z`
    member (number) on an element sets paint order (default: record order), an extra member like
    any other, not a schema change."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    els = [e for e in rec["elements"]
           if (kinds is None or e["kind"] in kinds) and (ids is None or e["id"] in ids)]
    els = sorted(els, key=lambda e: e.get("z", 0) if isinstance(e.get("z", 0), (int, float)) else 0)
    frames = {(e["frame"]["image"], e["frame"]["w"], e["frame"]["h"], e["frame"]["space"]) for e in rec["elements"]}
    if len(frames) != 1:
        raise ValueError(f"to_svg needs one frame; the record has {len(frames)}: convert with to_space first")
    _, W, H, _ = frames.pop()
    if style in ("raster",) or (style == "content" and any(e["kind"] in raster_kinds for e in els)):
        if image_href is None:
            raise ValueError(f"style={style!r} draws page pixels: pass image_href (a data: URI or a path)")
    src_by_id = {e["id"]: e for e in (source or rec)["elements"]}
    sw = stroke or max(1.0, round(min(W, H) / 400, 1))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" data-schema="{SCHEMA}" data-style="{style}">']
    if image_href is not None and style in ("raster", "content"):
        parts.append(f'<defs><image id="__src" x="0" y="0" width="{W}" height="{H}" preserveAspectRatio="none" '
                     f'href="{_esc(image_href)}"/></defs>')
    if style == "mask":
        parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#000"/>')
    elif style in ("content", "raster"):
        parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_esc(background or "#fff")}"/>')
    elif background:
        parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_esc(background)}"/>')
    leaves = _leaf_ids(rec) if style == "content" else set()
    for e in els:
        if style == "mask":
            attrs = f'id="{_esc(e["id"])}" data-kind="{_esc(e["kind"])}" fill="#fff" stroke="none"'
            parts.append(_shape(e, attrs))
            if source is not None and e["id"] in src_by_id and src_by_id[e["id"]]["bbox"] != e["bbox"]:
                parts.append(_shape(src_by_id[e["id"]], f'data-was="{_esc(e["id"])}" fill="#fff" stroke="none"'))
        elif style == "outline":
            grade = e.get("evidence", {}).get("grade", "")
            attrs = (f'id="{_esc(e["id"])}" data-kind="{_esc(e["kind"])}" data-grade="{_esc(grade)}" fill="none" '
                     f'stroke="{_SVG_STROKE.get(e["kind"], "#ff7f0e")}" stroke-width="{sw}"')
            parts.append(_shape(e, attrs))
        elif style == "raster":
            parts.append(_raster_from(e, src_by_id.get(e["id"], e), W, H))
        else:  # content
            if e["kind"] in raster_kinds:
                parts.append(_raster_from(e, src_by_id.get(e["id"], e), W, H))
            elif e["id"] in leaves and e["content"].get("text"):
                parts.append(_fitted_text(e, font_family))
    parts.append("</svg>")
    return "\n".join(parts)


def translate(rec, moves):
    """A copy of the record with elements moved: moves = {id: (dx, dy)}. An element's descendants
    move with it (a paragraph's lines, a table's rows and cells), unless they have their own move.
    bbox and polygon both shift; frame, content, order and evidence are untouched, so the moved
    record still says how each element was READ, and the render (style="raster", source=rec) is
    checkable against the original by id."""
    by_parent = {}
    for e in rec["elements"]:
        by_parent.setdefault(e.get("parent"), []).append(e["id"])
    eff = {}
    def walk(i, d):
        if i in eff:
            return
        eff[i] = d
        for c in by_parent.get(i, []):
            walk(c, moves.get(c, d))
    for i, d in moves.items():
        walk(i, d)
    out = []
    for e in rec["elements"]:
        e = json.loads(json.dumps(e))
        if e["id"] in eff:
            dx, dy = eff[e["id"]]
            x0, y0, x1, y1 = e["bbox"]
            e["bbox"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
            if "polygon" in e:
                e["polygon"] = [[x + dx, y + dy] for x, y in e["polygon"]]
        out.append(e)
    return {**{k: v for k, v in rec.items() if k != "elements"}, "elements": out}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _words(t):
    return re.findall(r"[a-z0-9]+", (t or "").lower())


def match(a, b, iou_min=0.5, kinds=None, dpi=None, text_min=0.6):
    """Rebuild-and-diff: pair the elements of record `b` with those of record `a` by IoU, after
    converting `b` into a's space (a dpi is needed if they differ). Greedy, best pair first
    (stdlib, no Hungarian solver), one-to-one. Returns pairs, the unmatched ids on each side, mean
    IoU over pairs, the share of each side that found a partner, and `text_agree`: of the pairs
    where both sides have text, the share whose words agree (difflib ratio >= text_min), or None.

    Geometry alone is NOT a sufficient check on text pages: measured on three scanned book
    pages, a y-flipped frame (the bottom-left-origin mistake) still paired 63-69 % of lines at mean
    IoU 0.45-0.64, because evenly spaced column lines are near mirror-symmetric. Read text_agree
    alongside the IoU numbers."""
    ea = [e for e in a["elements"] if kinds is None or e["kind"] in kinds]
    eb = [e for e in b["elements"] if kinds is None or e["kind"] in kinds]
    if not ea or not eb:
        return {"pairs": [], "unmatched_a": [e["id"] for e in ea], "unmatched_b": [e["id"] for e in eb],
                "text_agree": None, "mean_iou": 0.0, "recall_a": 0.0, "recall_b": 0.0}
    sp = ea[0]["frame"]["space"]
    eb = [to_space(e, sp, dpi) for e in eb]
    cand = []
    for i, x in enumerate(ea):
        for j, y in enumerate(eb):
            v = iou(x["bbox"], y["bbox"])
            if v >= iou_min:
                cand.append((v, i, j))
    cand.sort(reverse=True)
    ua, ub, pairs = set(range(len(ea))), set(range(len(eb))), []
    for v, i, j in cand:
        if i in ua and j in ub:
            ua.discard(i); ub.discard(j)
            pairs.append((ea[i]["id"], eb[j]["id"], round(v, 4)))
    byid_a, byid_b = {e["id"]: e for e in ea}, {e["id"]: e for e in eb}
    agree = []
    for ia, ib, _ in pairs:
        ta, tb = _words(byid_a[ia]["content"].get("text")), _words(byid_b[ib]["content"].get("text"))
        if ta and tb:
            agree.append(difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio() >= text_min)
    return {"pairs": pairs, "unmatched_a": [ea[i]["id"] for i in sorted(ua)],
            "unmatched_b": [eb[j]["id"] for j in sorted(ub)],
            "text_agree": round(sum(agree) / len(agree), 4) if agree else None,
            "mean_iou": round(sum(p[2] for p in pairs) / len(pairs), 4) if pairs else 0.0,
            "recall_a": round(len(pairs) / len(ea), 4), "recall_b": round(len(pairs) / len(eb), 4)}


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: page_record.py RECORD.json   (prints validate() problems; exit 1 if any)")
    with open(sys.argv[1]) as fh:
        problems = validate(json.load(fh))
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)
