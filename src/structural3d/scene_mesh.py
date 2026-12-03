"""scene_mesh: scene_solid's solids as a textured triangle mesh, baked from ONE picture, exported as
GLB, STL and OBJ.

scene_solid gives a posed body-18 figure a body of capsules and ellipsoids. This module is the next
step to a real 3D asset: it tessellates those solids into a triangle mesh with UVs, normals and
tangents; bakes a base-colour texture by projecting the SOURCE picture through the camera that took
it (only where the picture actually shows that bit of skin), and optionally a tangent-space normal
map from a per-pixel normal image; and writes the result for a viewer or game engine (GLB, with an
optional rigid skin so it imports as a posable character), a 3D printer (binary STL, millimetres)
and anything else (OBJ + MTL + PNG).

It is a first, honest rung. The geometry is a MANNEQUIN of capsules and ellipsoids, not a sculpted
body: no shoulders' or hips' flesh, no fingers, no face, no clothes. The texture shows what one
picture saw of that mannequin's surface; the rest is filled by guessing (see bake, fill).

numpy + Python stdlib only (zlib, struct, json). Runs on numpy 1.24 / Python 3.11 and numpy 2.x /
Python 3.12.

    from structural3d import scene_nd as nd, figure_poses as fp, scene_solid as ss, scene_mesh as sm

    joints = fp.joints(fp.pose("wave"), 1.75)
    solids = ss.figure_solids(joints)
    mesh = sm.mesh_of(solids, detail=16)          # {"vertices", "faces", "uvs", "normals", ...}
    sm.check(mesh)["watertight"]                  # True (each shell, after welding positions)
    cam = nd.Camera.look_at([0.6, 1.2, 4.0], [0, 0.95, 0], fov=30, size=(832, 1216))
    tex = sm.bake(mesh, picture, cam, size=1024)  # picture: (1216, 832, 3) uint8, row 0 at the top
    tex["coverage"]["share"]                      # 0.32 here: how much of the skin the picture showed
    sm.to_glb(mesh, "figure.glb", textures=tex, skeleton={"joints": joints})
    sm.to_stl(mesh, "figure.stl")                 # millimetres
    sm.to_obj(mesh, "figure.obj", textures=tex)   # figure.obj, figure.mtl, figure_base_color.png, ...

CONVENTIONS (the ones a consumer can get wrong; the last line says what was NOT checked)
    World       scene_nd's: right-handed, y up, metres. The same as glTF's, so the GLB needs no axis
                change (to_glb's y_up only guards that assumption).
    UV          glTF's: (0, 0) is the TOP-LEFT of the texture image, u grows to the right, v grows
                DOWN (row 0 of a texture array is v = 0). Texel (row y, column x) of a size x size
                texture is centred on uv ((x + 0.5) / size, (y + 0.5) / size).
    Tangents    glTF's TANGENT: xyz = the unit surface direction of INCREASING u (dP/du, made
                perpendicular to the normal); w = +1 or -1 so that
                    bitangent = cross(normal, tangent.xyz) * w
                points along DECREASING v, i.e. toward the TOP of the texture image (-dP/dv in glTF's
                v-down texture coordinates; +dP/dv in OpenGL's v-up ones, v_gl = 1 - v). Every vertex
                this module makes has w = +1 (charts are laid out unmirrored).
    Normal map  glTF 2.0 / OpenGL ("green up"): tangent space X = tangent, Y = bitangent (as above,
                toward the top of the image), Z = the mesh normal; RGB = xyz * 0.5 + 0.5, so flat is
                (128, 128, 255). A DirectX-convention consumer (green down): invert the green
                channel (G -> 255 - G).
    OBJ         OBJ's vt has v = 0 at the BOTTOM of the image: to_obj writes vt = (u, 1 - v); the PNGs
                are the same files as in the GLB (row 0 at the top).
    STL         binary STL, scene units (metres) x scale; scale 1000 (default) gives millimetres, what
                slicers assume.
    NOT VERIFIED in a real viewer (this sandbox has none): the tangent handedness and the normal
    map's green channel are implemented from the glTF 2.0 specification's text (as remembered) and
    tested against finite differences of position over uv; open the demo GLB in a glTF viewer
    (e.g. the Khronos sample viewer) and check a bump reads as a bump before trusting it.

mesh_of(solids, detail=16) -> mesh
    solids  a list of scene_solid solids (figure_solids() output, or hand-made):
                capsule    {"type": "capsule", "a", "b", "radius"}        (a == b: a ball)
                ellipsoid  {"type": "ellipsoid", "centre", "axes", "radii"}
                box        {"type": "box", "centre", "axes", "half"}       (12 triangles)
            "part" names each solid's shell (default "solid_<i>"). A "plane" is refused: it is
            infinite. Fields are checked exactly as scene_solid.raycast checks them.
    detail  an integer >= 4 (default 16): segments around every capsule and ellipsoid. A capsule is
            a cylinder (one band along it) and two hemispherical caps of detail // 2 rings each; an
            ellipsoid is a UV sphere of detail // 2 latitude bands, scaled by its radii along its
            axes (its pole axis is axes[1], the figure's "up" for the head and trunk). A box is 12
            triangles whatever the detail.
    Each solid becomes its OWN closed shell, outward-wound (counter-clockwise seen from outside),
    with no degenerate triangle. Poles are single POSITIONS (triangle fans); for the UVs the pole
    vertex is duplicated once per segment, and the u = 0 seam column is duplicated at u = 1: UV
    seams duplicate vertices, as glTF requires. So a shell is WATERTIGHT AFTER WELDING COINCIDENT
    POSITIONS (weld()), not as indexed. Every vertex lies on its solid's analytic surface (to about
    1e-15 of the scene's size); vertex normals are the analytic outward unit normals.
    UV charts: one rectangle per solid, packed into the unit square by a shelf packer, at least
    PAD_TEXELS (6) texels of a 1024 texture from the chart's edge to the next chart's, each chart's
    area proportional to its solid's surface area (an approximation for the ellipsoids). Inside a
    chart u runs AROUND the axis and v ALONG it (the caps continue v): for a capsule v = 0 at the
    end beyond `a` (the proximal end for figure_solids' limbs), for an ellipsoid at the +axes[1]
    pole (the top of the head and trunk). u = 0 (the seam) is at the figure's BACK: the direction
    -forward (the trunk's axes[2], else the head's, else world -z) made perpendicular to the axis,
    so u = 0.5 is the front of every limb, and l_ / r_ twins of a symmetric pose are mirror images
    of each other at u <-> 1 - u (bake's fill uses that). A box's chart holds its six faces as a
    3 x 2 grid of cells.
    Returns (numpy arrays):
        vertices  (n, 3) float64       faces  (m, 3) int64 (vertex indices)
        uvs       (n, 2) float64 in [0, 1], glTF convention (v = 0 at the TOP of the image)
        normals   (n, 3) unit, outward
        tangents  (n, 4): xyz unit along +u, w = +1 (see CONVENTIONS)
        part      (n,) int: the vertex's shell = index into parts and solids
        parts     [name per solid, in solid order]
        charts    [{"part": name, "uv": [u0, v0, u1, v1]} per solid]: the chart's rectangle (v0 < v1)
        shells    [(first_face, n_faces) per solid]
        solids    the solids as given (copied), for bake's occlusion test and to_glb's skin
        detail    the detail used
    ValueError on a solids list that is empty or not a list, an unknown or bad solid, a plane, a
    bad detail (naming what is valid).

weld(mesh, tol=1e-9) -> (vertices (k, 3), faces (m', 3))
    Positions equal to within `tol` on a grid of `tol` (exact copies, which is what this module's
    seams and poles are, always merge) become one vertex; a face that collapses (two corners
    welded together) is dropped. For watertightness tests and STL.

check(mesh) -> {"watertight", "shells", "boundary_edges", "nonmanifold_edges", "degenerate_faces",
                "volume", "area", "bounds", "overlapping_shells", "overlaps"}
    On the welded mesh. watertight: True when EVERY shell is closed: each of its edges is in exactly
    two of its faces, once in each direction. shells: [{"part", "watertight", "volume", "area",
    "boundary_edges", "nonmanifold_edges"} per solid]. boundary_edges / nonmanifold_edges: totals
    (an edge in one face / in more than two, or twice in the same direction). degenerate_faces:
    faces of zero area (relative 1e-12 of the bounds' diagonal squared) or with a repeated vertex.
    volume: the SUM of the shells' signed volumes (divergence theorem; > 0 when outward-wound); the
    shells of neighbouring body parts OVERLAP at the joints by design (the union is the body), so
    this is more than the body's volume. area: the total triangle area. bounds: [[min x, y, z],
    [max x, y, z]]. overlapping_shells: True when a vertex of one shell lies strictly inside
    another shell's solid (always the case for a figure_solids figure); overlaps: the
    [part, part] pairs. A slicer unions overlapping closed shells and prints the body; a consumer
    that needs ONE closed manifold surface (a boolean union, a remesh) must do it itself: this
    module does not.

bake(mesh, image, camera, size=1024, normals=None, solids=None, fill="mirror") -> textures
    mesh    a mesh_of() result whose vertices are in the camera's WORLD.
    image   the SOURCE picture: (H, W, 3) (or (H, W, 4): alpha ignored) uint8, or float in [0, 1];
            row 0 at the top. It is the camera's picture: when camera.size is (w, h), a picture
            point (x, y) is read at image pixel (x * W / w, y * H / h) (so a picture smaller than
            camera.size, e.g. a pointmap made with step > 1, still lines up).
    camera  the scene_nd 3D Camera that took it (Camera / Camera.look_at; any lens whose
            unproject() serves, as in scene_solid.pointmap; a Chain or composite is refused).
    size    texture side in texels, an integer 16..8192 (default 1024).
    normals optional (Hn, Wn, 3) float array: per-pixel CAMERA-frame unit surface normals of the
            picture (x right, y down, z forward: what MoGe and scene_solid.pointmap give; a normal
            facing the camera has z < 0). NaN where there is none. Read like `image` (any size).
    solids  optional extra occluders (scene_solid solids, planes allowed: a floor, a prop) ADDED to
            mesh["solids"] for the visibility test.
    fill    what the texels the picture did not show get: "mirror" (default), "mean" or "none".
    mask    optional (Hm, Wm) bool picture mask, read like `image` (any size): True where the picture shows the
            figure. A texel whose pixel is False is NOT seen (condition (d) below), so it is filled instead of taking
            the colour of whatever is behind a mannequin that is wider than the person (measured: 12 to 13.5 %
            of the seen texels on three real pictures were background). scene_asset.person_mask() makes one from a
            point map: ~(background | in_front).
    For every texel of the size x size atlas whose centre lies in a triangle (rasterised in UV
    space; barycentric interpolation), the surface point is the triangle's point pushed onto its
    solid's analytic surface (so a coarse tessellation does not shift the projection; the push is
    at most the facet's sagitta), and its normal and tangent are the vertex attributes
    interpolated as a renderer interpolates them. The point is SEEN when
        (a) it projects inside the picture (camera.view "inside"; the camera's size, else the
            image's),
        (b) it faces the camera: dot(normal, toward the eye along the line of sight) >
            FACING_MIN_COS = cos 80 degrees (grazing surface is too smeared to sample), and
        (c) nothing is in front of it: scene_solid.raycast of the line of sight against
            mesh["solids"] + solids hits nothing nearer than the point (relative tolerance
            VISIBLE_TOL = 1e-6). The surface of a limb INSIDE its neighbour (at a joint) is
            therefore never seen.
        (d) with `mask`: the mask is True at its pixel.
    A seen texel takes the picture's colour there (bilinear, between pixel centres). With
    `normals`, a seen texel whose normal is finite also gets that normal (camera -> world ->
    the mesh's tangent space at the texel: X tangent, Y bitangent, Z normal; RGB = xyz * 0.5 + 0.5);
    every other texel's normal is flat (128, 128, 255).
    fill, for texels that are in a triangle but not seen, in this order:
        "mirror"  1. mirror_twin: a part with a left/right twin (l_forearm <-> r_forearm, and any
                     l_X <-> r_X pair present) takes the twin chart's texel at the mirrored chart
                     position (u -> 1 - u within the chart, same v), when THAT texel was seen;
                  2. mirror_self: the same part's texel at the front <-> back mirrored position
                     (u -> 0.5 - u, modulo 1, within the chart), when seen; for head, trunk, neck
                     and any part without a twin this is the first step;
                  3. part_mean: the part's mean seen colour; 4. figure_mean: the mean seen colour
                     of the whole mesh; 5. grey (128, 128, 128). Box charts skip steps 1-2.
        "mean"    steps 3-5 only.
        "none"    left black, alpha 0.
    Then every chart is dilated by DILATE_TEXELS (4 at 1024, in proportion at other sizes) texels
    into the padding round it (base colour and normal map), so that bilinear and mipmapped sampling
    at a chart's edge does not bleed black; with "none" only seen texels are dilated, and only into
    texels outside every triangle.
    Returns (numpy arrays):
        base_color  (size, size, 3) uint8
        alpha       (size, size) uint8: 255 at texels inside a triangle (with "none": seen texels
                    only), 0 elsewhere (also where dilation coloured the padding)
        normal      (size, size, 3) uint8, tangent space as above
        seen        (size, size) bool: coloured from the picture itself
        coverage    {"texels": texels inside a triangle, "seen": seen texels, "share": seen / texels,
                     "by_part": {part: share}}: the honest number, how much of the asset's skin the
                     one picture showed. From the front about 0.32 for the "wave" figure: half the
                     skin faces the camera, less the grazing band beyond 80 degrees, less the skin
                     buried inside neighbouring shells at the joints, less what is occluded.
        filled      {"mirror_twin", "mirror_self", "part_mean", "figure_mean", "grey"}: texel counts
        (beyond the contract; the tests read them, and they are useful:)
        points      (size, size, 3) float32: the texel's world surface point, NaN outside triangles
        chart       (size, size) int16: the texel's shell (solid index), -1 outside triangles
        source      (size, size) uint8: how the texel got its colour, an index into SOURCES
                    ("empty", "seen", "mirror_twin", "mirror_self", "part_mean", "figure_mean",
                    "grey", "unfilled", "dilated")
    ValueError on a mesh that is not a mesh_of() result, a bad image, camera, size, normals, solids
    or fill (naming the three).

png_bytes(array) -> bytes
    A PNG (8-bit, non-interlaced, zlib level 6, Sub filter) of an (H, W) gray, (H, W, 3) RGB or
    (H, W, 4) RGBA uint8 array, row 0 at the top. ValueError on another shape or dtype.
read_png(data) -> array
    The inverse, for 8-bit non-interlaced gray (H, W), gray+alpha (H, W, 2), RGB (H, W, 3) and
    RGBA (H, W, 4) PNGs with any of the five filter types; data is bytes or a file path. Chunk
    CRCs are checked. ValueError on anything else (palette, 16-bit, interlaced, a bad CRC). Pure
    Python for the Average and Paeth filters: about a second per megapixel that uses them.

to_obj(mesh, path, textures=None, name="figure") -> [paths written]
    path "dir/stem.obj" (the directory must exist). Writes stem.obj (v, vt, vn, one `g` group per
    part, f v/vt/vn, 1-based), stem.mtl (material `name`: Kd 1 1 1, Ks 0, map_Kd
    stem_base_color.png; with a normal map also `norm stem_normal.png` and `map_Bump
    stem_normal.png`), and the PNGs from `textures` (a bake() result; None: no PNGs, a grey Kd).
    vt is (u, 1 - v): OBJ's v is up. OBJ carries no tangents: a consumer rebuilds its own
    (usually MikkTSpace), which can differ slightly from this module's at the seams.

to_stl(mesh, path, scale=1000.0, weld_positions=True) -> {"path", "triangles", "bounds_mm"}
    BINARY STL (80-byte header, uint32 count, 50 bytes per triangle): positions x scale (metres
    -> millimetres by default), the face normals recomputed from the corners (unit, outward).
    weld_positions: weld() first (drops faces that collapse; none do for mesh_of output).
    bounds_mm: [[min], [max]] of the written positions. The overlapping shells are written as they
    are: slicers union them.

to_glb(mesh, path, textures=None, name="figure", skeleton=None, y_up=True)
        -> {"path", "bytes", "vertices", "triangles", "skinned"}
    A glTF 2.0 binary: one mesh, one primitive (triangles) with POSITION (min / max), NORMAL,
    TANGENT, TEXCOORD_0, indices (uint16 when the vertex count allows, else uint32), one material
    (pbrMetallicRoughness: baseColorTexture when textures are given, metallicFactor 0,
    roughnessFactor 0.8; normalTexture when given), the PNGs embedded as bufferViews, a linear /
    clamp-to-edge sampler, asset.generator naming this module. Every bufferView 4-byte aligned.
    The texture's alpha is not written (an opaque material).
    skeleton  optional {"joints": {body-18 name: [x, y, z]}, "weights"?: (joints (n, 4), weights (n, 4))}: the
            joints of the pose the mesh is IN (its bind pose). With "weights" (scene_rig.top4) the
            skin is SMOOTH, four influences per vertex; without, rigid as below. Then the GLB has a RIGID SKIN: one joint node per body-part group, a tree
            rooted at "pelvis":
                pelvis -> trunk -> neck -> head;  trunk -> l_/r_upper_arm -> forearm -> hand;
                pelvis -> l_/r_thigh -> shin -> foot
            (SKIN_JOINTS, SKIN_PARENT), each node at its part's proximal joint (pelvis and trunk at
            the hips' midpoint, neck at the neck joint, head at the neck capsule's top end, arm
            parts at shoulder / elbow / wrist, leg parts at hip / knee / ankle; a missing joint
            takes its parent's place), translation only, inverse bind matrices accordingly, and
            JOINTS_0 / WEIGHTS_0 binding every vertex with weight 1.0 to its own part's joint (a
            part outside the tree, e.g. a prop box, to "pelvis"). The BIND POSE IS THE FITTED POSE,
            not a T-pose, and the weights are RIGID (no smooth skinning): bending a joint creases
            the overlap between two shells instead of a skin.
    y_up    must be True (scene_nd's world is already glTF's frame); False raises ValueError.

read_glb(path_or_bytes) -> {"json": dict, "bin": bytes, "accessor": callable(index) -> array}
    A small GLB reader (also for other tools' GLBs, e.g. a point-map mesh): header and chunk
    checks; accessor(i) honours byteOffset (view and accessor) and byteStride, the component
    types BYTE, UNSIGNED_BYTE, SHORT, UNSIGNED_SHORT, UNSIGNED_INT, FLOAT and the types SCALAR
    (-> (count,)), VEC2/3/4 (-> (count, k)) and MAT2/3/4 (-> (count, k, k), the matrices
    themselves: glTF stores them column-major, M[i] @ column vector works). Integers are returned
    as stored ("normalized" is not applied). Sparse accessors, external buffers and data URIs are
    refused (ValueError).

Limits a caller must know:
  * Mannequin geometry: the solids' union, not a body. The shells overlap at the joints (check()
    says so); a single closed manifold needs a boolean union or a remesh, not done here.
  * One picture shows about half the skin: coverage.share is the honest fraction, and everything
    else is mirrored or averaged colour, not seen colour. A picture of a real person also differs
    from the mannequin's surface (clothes, flesh beyond the capsules): colours land on the
    mannequin where the picture shows them through the recovered camera, misregistered by
    however far the true body is from the solids.
  * Edges: a texel within about a pixel of a silhouette, or of where one part passes in front of
    another, is sampled bilinearly across that edge, so it mixes both sides (background colour,
    the occluder's colour, NaN normals -> flat). The tests measure colours away from such edges;
    a real picture with a matte would want the mask eroded by a pixel first.
  * Lighting is baked in: the base colour is the picture's shaded colour, not albedo.
  * The skin is rigid and bound in the fitted pose (see to_glb).
  * Texel density is uniform per chart, not per surface: the poles of every chart are squeezed.
"""

import json
import math
import os
import struct
import zlib

import numpy as np

from . import scene_solid as ss

__all__ = ["mesh_of", "weld", "check", "bake", "png_bytes", "read_png", "to_obj", "to_stl", "to_glb",
           "read_glb", "SOURCES", "SKIN_JOINTS", "SKIN_PARENT"]

GENERATOR = "structural3d scene_mesh"
#: padding from a chart's edge to its cell's edge, in texels of a 1024 texture (so >= 12 between charts)
PAD_TEXELS = 6
ATLAS_REF = 1024
#: a texel is seen only when its surface faces the camera within 80 degrees
FACING_MIN_COS = math.cos(math.radians(80.0))
#: the line of sight may hit something at most this fraction of the distance nearer than the point
VISIBLE_TOL = 1e-6
#: chart dilation, in texels of a 1024 texture
DILATE_TEXELS = 4
FILLS = ("mirror", "mean", "none")
SOURCES = ("empty", "seen", "mirror_twin", "mirror_self", "part_mean", "figure_mean", "grey", "unfilled",
           "dilated")
_SRC = {k: i for i, k in enumerate(SOURCES)}
MESH_TYPES = ("capsule", "ellipsoid", "box")

SKIN_JOINTS = ("pelvis", "trunk", "neck", "head",
               "l_upper_arm", "l_forearm", "l_hand", "r_upper_arm", "r_forearm", "r_hand",
               "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot")
SKIN_PARENT = {"pelvis": None, "trunk": "pelvis", "neck": "trunk", "head": "neck",
               "l_upper_arm": "trunk", "l_forearm": "l_upper_arm", "l_hand": "l_forearm",
               "r_upper_arm": "trunk", "r_forearm": "r_upper_arm", "r_hand": "r_forearm",
               "l_thigh": "pelvis", "l_shin": "l_thigh", "l_foot": "l_shin",
               "r_thigh": "pelvis", "r_shin": "r_thigh", "r_foot": "r_shin"}
# the body-18 joint at each part's proximal end (pelvis / trunk: the hips' midpoint; head: the neck
# capsule's top end, else the neck joint)
_SKIN_AT = {"neck": "neck", "l_upper_arm": "l_shoulder", "r_upper_arm": "r_shoulder",
            "l_forearm": "l_elbow", "r_forearm": "r_elbow", "l_hand": "l_wrist", "r_hand": "r_wrist",
            "l_thigh": "l_hip", "r_thigh": "r_hip", "l_shin": "l_knee", "r_shin": "r_knee",
            "l_foot": "l_ankle", "r_foot": "r_ankle"}


# =============================================================== small helpers

def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _norm_rows(X):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return X / np.where(n > 0, n, 1.0)


def _twin(name):
    if isinstance(name, str) and name[:2] in ("l_", "r_"):
        return ("r_" if name[:2] == "l_" else "l_") + name[2:]
    return None


# =============================================================== tessellation

def _figure_frame(solids):
    """(forward, up) unit vectors of the figure: the trunk's axes, else the head's, else world z, y."""
    for want in ("trunk", "head"):
        for s in solids:
            if s.get("part") == want and s.get("type") == "ellipsoid":
                A = np.asarray(s["axes"], dtype=float)
                return A[2] / np.linalg.norm(A[2]), A[1] / np.linalg.norm(A[1])
    return np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])


def _grid(rings, S):
    """Assemble a surface of revolution. rings: list (top, v = 0, first) of dicts with arrays over the
    columns: "pole" bool; "P", "N", "T" (S + 1 or, for a pole, S rows, 3); "u" (cols,), "v" float.
    Returns (P, N, T, UV(local), faces)."""
    P, N, T, UV, idx = [], [], [], [], []
    n = 0
    for r in rings:
        k = len(r["u"])
        P.append(r["P"]); N.append(r["N"]); T.append(r["T"])
        UV.append(np.column_stack([r["u"], np.full(k, r["v"])]))
        idx.append(np.arange(n, n + k))
        n += k
    F = []
    i = np.arange(S)
    for j in range(len(rings) - 1):
        r0, r1 = idx[j], idx[j + 1]
        if rings[j]["pole"]:
            F.append(np.column_stack([r0[i], r1[i], r1[i + 1]]))
        elif rings[j + 1]["pole"]:
            F.append(np.column_stack([r0[i], r1[i], r0[i + 1]]))
        else:
            F.append(np.column_stack([r0[i], r1[i + 1], r0[i + 1]]))
            F.append(np.column_stack([r0[i], r1[i], r1[i + 1]]))
    return np.vstack(P), np.vstack(N), np.vstack(T), np.vstack(UV), np.vstack(F)


def _columns(S, pole):
    """Angles and u of a ring's columns: S + 1 (seam duplicated at u = 1) or S pole copies."""
    if pole:
        u = (np.arange(S) + 0.5) / S
    else:
        u = np.arange(S + 1) / S
    phi = 2.0 * np.pi * u
    if not pole:
        phi[-1] = 0.0                    # the seam copy: bitwise the same as column 0
    return u, phi


def _capsule_shell(a, b, r, detail, fwd, up):
    S, k = detail, detail // 2
    ab = b - a
    L = float(np.linalg.norm(ab))
    w = ab / L if L > 1e-12 else -up
    back = -fwd
    e1 = back - (back @ w) * w
    if np.linalg.norm(e1) < 0.1:                       # axis (nearly) along forward: use up instead
        e1 = up - (up @ w) * w
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e1, w)
    M = np.pi * r + (L if L > 1e-12 else 0.0)
    rings = []

    def ring(centre, ax, rad, s, pole):
        u, phi = _columns(S, pole)
        c, sn = np.cos(phi)[:, None], np.sin(phi)[:, None]
        rho = c * e1 + sn * e2
        tan = -sn * e1 + c * e2
        nrm = ax * w + rad * rho
        rings.append({"pole": pole, "P": centre + r * nrm, "N": nrm, "T": tan, "u": u, "v": s / M})

    for i in range(k + 1):                             # the cap round a: pole (v = 0) to equator
        al = i * (np.pi / 2) / k
        ring(a, -math.cos(al), math.sin(al), r * al, i == 0)
    if L > 1e-12:
        ring(b, 0.0, 1.0, np.pi * r / 2 + L, False)    # the cylinder's far edge
    for j in range(1, k + 1):                          # the cap round b
        be = j * (np.pi / 2) / k
        ring(b, math.sin(be), math.cos(be), np.pi * r / 2 + L + r * be, j == k)
    P, N, T, UV, F = _grid(rings, S)
    W, H = 2 * np.pi * r, M
    area = 2 * np.pi * r * L + 4 * np.pi * r * r
    return P, N, T, UV, F, (W, H), area


def _ramanujan(a, b):
    return np.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def _ellipsoid_shell(c, A, radii, detail):
    S, k = detail, max(2, detail // 2)
    sgn = 1.0 if np.linalg.det(A) > 0 else -1.0
    # local axes frame: x = axes[0], y = axes[1] (the pole: v = 0 at +y), z = axes[2] (forward)
    w = np.array([0.0, -1.0, 0.0])
    e1 = np.array([0.0, 0.0, -1.0])                    # u = 0 at the back
    e2 = np.cross(e1, w) * sgn                         # mirrored axes: turn the other way round
    rings = []
    for j in range(k + 1):
        th = j * np.pi / k
        pole = j in (0, k)
        u, phi = _columns(S, pole)
        cp, sp = np.cos(phi)[:, None], np.sin(phi)[:, None]
        p = math.cos(th) * (-w) + math.sin(th) * (cp * e1 + sp * e2)
        if pole:
            p = np.broadcast_to(-w if j == 0 else w, p.shape).copy()
        tl = -sp * e1 + cp * e2
        rings.append({"pole": pole, "P": c + (radii * p) @ A, "N": _norm_rows((p / radii) @ A),
                      "T": _norm_rows((radii * tl) @ A), "u": u, "v": th / np.pi})
    P, N, T, UV, F = _grid(rings, S)
    a_, b_, c_ = radii
    W = _ramanujan(radii[0], radii[2])
    H = _ramanujan(radii[1], (radii[0] + radii[2]) / 2) / 2
    p_ = 1.6075
    area = 4 * np.pi * (((a_ * b_) ** p_ + (a_ * c_) ** p_ + (b_ * c_) ** p_) / 3) ** (1 / p_)
    return P, N, T, UV, F, (W, H), area


def _box_shell(c, A, h):
    P, N, T, UV, F = [], [], [], [], []
    m = 0.06                                           # inset of a face inside its cell (cell units)
    cell = 0
    for k in range(3):
        for s in (1.0, -1.0):
            n = s * A[k]
            ku, kv = (k + 1) % 3, (k + 2) % 3
            tu = A[ku]
            tv = np.cross(tu, n)
            hu, hv = h[ku], h[kv]                      # tv is +-A[kv]
            col, row = cell % 3, cell // 3
            base = len(P) * 4
            corners = []
            uvs = []
            for (x, y) in ((0, 0), (1, 0), (0, 1), (1, 1)):
                corners.append(c + h[k] * n + (2 * x - 1) * hu * tu + (2 * y - 1) * hv * tv)
                uvs.append(((col + m + x * (1 - 2 * m)) / 3.0, (row + m + y * (1 - 2 * m)) / 2.0))
            P.append(np.array(corners)); N.append(np.tile(n, (4, 1))); T.append(np.tile(tu, (4, 1)))
            UV.append(np.array(uvs))
            c00, c10, c01, c11 = base, base + 1, base + 2, base + 3
            F.append(np.array([[c00, c11, c10], [c00, c01, c11]]))
            cell += 1
    area = 8 * (h[0] * h[1] + h[1] * h[2] + h[0] * h[2])
    return np.vstack(P), np.vstack(N), np.vstack(T), np.vstack(UV), np.vstack(F), (3.0, 2.0), area


def _shelf(dims, order, s, pad):
    x = y = shelf = 0.0
    rects = [None] * len(dims)
    for i in order:
        w, h = dims[i][0] * s + 2 * pad, dims[i][1] * s + 2 * pad
        if w > 1.0:
            return None
        if x + w > 1.0:
            y, x, shelf = y + shelf, 0.0, 0.0
        rects[i] = (x + pad, y + pad, x + w - pad, y + h - pad)
        x += w
        shelf = max(shelf, h)
    if y + shelf > 1.0:
        return None
    return rects


def _pack(dims, pad):
    """Shelf-pack rectangles (w, h) (any unit) into the unit square at the largest common scale."""
    dims = [tuple(float(v) for v in d) for d in dims]
    order = sorted(range(len(dims)), key=lambda i: (-dims[i][1], -dims[i][0], i))
    lo, hi = 0.0, 1.0 / max(max(d) for d in dims)
    best = _shelf(dims, order, 1e-9, pad)
    if best is None:
        raise ValueError(f"too many solids ({len(dims)}) to pack their UV charts with {PAD_TEXELS} texels of padding")
    for _ in range(60):
        mid = (lo + hi) / 2
        r = _shelf(dims, order, mid, pad)
        if r is None:
            hi = mid
        else:
            lo, best = mid, r
    return best


def mesh_of(solids, detail=16):
    """The solids as one triangle mesh of closed shells with a UV atlas (see the module docstring)."""
    if isinstance(solids, dict) or not isinstance(solids, (list, tuple)):
        raise ValueError("solids must be a LIST of scene_solid solid dicts (capsule, ellipsoid, box)")
    if len(solids) == 0:
        raise ValueError("solids is empty: give at least one capsule, ellipsoid or box")
    if not _is_int(detail) or detail < 4 or detail > 1024:
        raise ValueError(f"detail must be an integer from 4 to 1024 (segments around each solid), got {detail!r}")
    detail = int(detail)
    solids = list(solids)
    for i, s in enumerate(solids):
        if not isinstance(s, dict):
            raise ValueError(f"solid {i}: a solid is a dict with a 'type' ({', '.join(MESH_TYPES)}), "
                             f"got {type(s).__name__}")
        if s.get("type") == "plane":
            raise ValueError(f"solid {i}: a plane is infinite and cannot be meshed; the types mesh_of takes are "
                             f"{', '.join(MESH_TYPES)} (give a floor as a thin box, or leave it out)")
        if s.get("type") not in MESH_TYPES:
            raise ValueError(f"solid {i}: unknown solid type {s.get('type')!r}; the types mesh_of takes are "
                             f"{', '.join(MESH_TYPES)}")
    prep = [ss._prepare(s, i) for i, s in enumerate(solids)]      # scene_solid's own field checks
    fwd, up = _figure_frame(solids)
    shells = []
    for (kind, prm, _, _) in prep:
        if kind == "capsule":
            a, b, r, _L = prm
            shells.append(_capsule_shell(a, b, r, detail, fwd, up))
        elif kind == "ellipsoid":
            shells.append(_ellipsoid_shell(*prm, detail))
        else:
            shells.append(_box_shell(*prm))
    dims = []
    for sh_ in shells:
        W, H = sh_[5]
        k = math.sqrt(sh_[6] / (W * H))
        dims.append((W * k, H * k))
    rects = _pack(dims, PAD_TEXELS / ATLAS_REF)
    V, N, T, UV, F, part, shell_rng, charts, parts = [], [], [], [], [], [], [], [], []
    nv = nf = 0
    for i, (sh_, rect) in enumerate(zip(shells, rects)):
        P, Nn, Tt, uvl, Ff = sh_[:5]
        u0, v0, u1, v1 = rect
        V.append(P); N.append(Nn); T.append(Tt)
        UV.append(np.column_stack([u0 + uvl[:, 0] * (u1 - u0), v0 + uvl[:, 1] * (v1 - v0)]))
        F.append(Ff + nv)
        part.append(np.full(len(P), i))
        shell_rng.append((nf, len(Ff)))
        name = solids[i].get("part")
        name = name if isinstance(name, str) and name else f"solid_{i}"
        parts.append(name)
        charts.append({"part": name, "uv": [float(u0), float(v0), float(u1), float(v1)]})
        nv += len(P)
        nf += len(Ff)
    T = np.vstack(T)
    return {"vertices": np.vstack(V).astype(np.float64), "faces": np.vstack(F).astype(np.int64),
            "uvs": np.clip(np.vstack(UV), 0.0, 1.0), "normals": _norm_rows(np.vstack(N)),
            "tangents": np.column_stack([_norm_rows(T), np.ones(len(T))]),
            "part": np.concatenate(part).astype(np.int64), "parts": parts, "charts": charts,
            "shells": shell_rng, "solids": [dict(s) for s in solids], "detail": detail}


_MESH_KEYS = ("vertices", "faces", "uvs", "normals", "tangents", "part", "parts", "charts", "shells", "solids")


def _check_mesh(mesh):
    if not isinstance(mesh, dict) or any(k not in mesh for k in _MESH_KEYS):
        raise ValueError(f"mesh must be a mesh_of() result (a dict with {', '.join(_MESH_KEYS)})")
    V = np.asarray(mesh["vertices"], dtype=float)
    F = np.asarray(mesh["faces"])
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
        raise ValueError("mesh['vertices'] must be (n, 3) and mesh['faces'] (m, 3)")
    if len(F) and (F.min() < 0 or F.max() >= len(V)):
        raise ValueError("mesh['faces'] index vertices that do not exist")
    return V, F.astype(np.int64)


# =============================================================== weld / check

def weld(mesh, tol=1e-9):
    """(vertices, faces) with coincident positions merged (see the module docstring)."""
    V, F = _check_mesh(mesh)
    if not (isinstance(tol, (int, float)) and not isinstance(tol, bool) and tol > 0):
        raise ValueError(f"tol must be a positive number, got {tol!r}")
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    Fw = inv[F]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    return V[first], Fw[ok]


def _edge_stats(F):
    """(boundary, nonmanifold) edge counts of one shell's faces."""
    if len(F) == 0:
        return 0, 0
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    fwd = (a < b).astype(np.int64)
    key = lo * (int(max(hi.max(), 0)) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], fwd[order]
    uniq, start, count = np.unique(ks, return_index=True, return_counts=True)
    nfwd = np.add.reduceat(fs, start)
    boundary = int(np.sum(count == 1))
    nonman = int(np.sum((count > 2) | ((count == 2) & (nfwd != 1))))
    return boundary, nonman


def _inside(s, P, margin):
    """True where the points are strictly inside the solid by more than margin."""
    kind = s["type"]
    if kind == "capsule":
        a, b, r = np.asarray(s["a"], float), np.asarray(s["b"], float), float(s["radius"])
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) < r - margin
    if kind == "ellipsoid":
        q = ((P - np.asarray(s["centre"], float)) @ np.asarray(s["axes"], float).T) / np.asarray(s["radii"], float)
        return np.linalg.norm(q, axis=1) < 1.0 - margin / float(np.max(s["radii"]))
    q = np.abs((P - np.asarray(s["centre"], float)) @ np.asarray(s["axes"], float).T)
    return np.all(q < np.asarray(s["half"], float) - margin, axis=1)


def check(mesh):
    """Watertightness, volume, area, bounds and overlaps of a mesh (see the module docstring)."""
    V, F = _check_mesh(mesh)
    Vw, Fall = weld(mesh)
    key = np.round(V / 1e-9).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) if len(V) else 1.0
    shells, tb, tn, vol, area, degen = [], 0, 0, 0.0, 0.0, 0
    for i, (f0, nfc) in enumerate(mesh["shells"]):
        Fi = inv[F[f0:f0 + nfc]]
        rep = (Fi[:, 0] == Fi[:, 1]) | (Fi[:, 1] == Fi[:, 2]) | (Fi[:, 0] == Fi[:, 2])
        p0, p1, p2 = Vw[Fi[:, 0]], Vw[Fi[:, 1]], Vw[Fi[:, 2]]
        cr = np.cross(p1 - p0, p2 - p0)
        a2 = np.linalg.norm(cr, axis=1)
        degen += int(np.sum(rep | (a2 <= 2e-12 * diag * diag)))
        b, n = _edge_stats(Fi[~rep])
        v = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2)))) / 6.0
        ar = float(np.sum(a2)) / 2.0
        shells.append({"part": mesh["parts"][i], "watertight": b == 0 and n == 0 and nfc > 0,
                       "volume": v, "area": ar, "boundary_edges": b, "nonmanifold_edges": n})
        tb, tn, vol, area = tb + b, tn + n, vol + v, area + ar
    overlaps = []
    part = np.asarray(mesh["part"])
    sol = mesh["solids"]
    for i in range(len(sol)):
        Pi = V[part == i]
        for j in range(len(sol)):
            if i != j and sol[j].get("type") in MESH_TYPES and len(Pi) and \
                    np.any(_inside(sol[j], Pi, 1e-9 * max(diag, 1e-12))):
                pr = sorted([mesh["parts"][i], mesh["parts"][j]])
                if pr not in overlaps:
                    overlaps.append(pr)
    return {"watertight": bool(shells) and all(s["watertight"] for s in shells), "shells": shells,
            "boundary_edges": tb, "nonmanifold_edges": tn, "degenerate_faces": degen,
            "volume": vol, "area": area,
            "bounds": [V.min(axis=0).tolist(), V.max(axis=0).tolist()] if len(V) else [[0.0] * 3, [0.0] * 3],
            "overlapping_shells": bool(overlaps), "overlaps": overlaps}


# =============================================================== rasterising in UV space

def _raster(uv, faces, size):
    """Which triangle covers each texel centre. Returns (tri (size*size,) int, -1 = none;
    bary (size*size, 3))."""
    X = uv[faces] * size - 0.5                         # (m, 3, 2): texel centres at integers
    tri = np.full(size * size, -1, dtype=np.int64)
    bary = np.zeros((size * size, 3))
    A, B, C = X[:, 0], X[:, 1], X[:, 2]
    d = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    good = np.abs(d) > 1e-12
    x0 = np.clip(np.ceil(X[..., 0].min(axis=1) - 1e-9), 0, size - 1).astype(np.int64)
    x1 = np.clip(np.floor(X[..., 0].max(axis=1) + 1e-9), 0, size - 1).astype(np.int64)
    y0 = np.clip(np.ceil(X[..., 1].min(axis=1) - 1e-9), 0, size - 1).astype(np.int64)
    y1 = np.clip(np.floor(X[..., 1].max(axis=1) + 1e-9), 0, size - 1).astype(np.int64)
    nx, ny = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    cnt = np.where(good, nx * ny, 0)
    ids = np.nonzero(cnt)[0]
    budget = 1 << 22
    start = 0
    csum = np.cumsum(cnt[ids])
    while start < len(ids):
        base = csum[start - 1] if start else 0
        stop = int(np.searchsorted(csum, base + budget, side="right"))
        stop = max(stop, start + 1)
        t = ids[start:stop]
        c = cnt[t]
        rep = np.repeat(np.arange(len(t)), c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        tt = t[rep]
        px = x0[tt] + off % nx[tt]
        py = y0[tt] + off // nx[tt]
        ax, ay = A[tt, 0], A[tt, 1]
        b1 = ((px - ax) * (C[tt, 1] - ay) - (py - ay) * (C[tt, 0] - ax)) / d[tt]
        b2 = ((B[tt, 0] - ax) * (py - ay) - (B[tt, 1] - ay) * (px - ax)) / d[tt]
        b0 = 1.0 - b1 - b2
        ok = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        flat = py[ok] * size + px[ok]
        tri[flat] = tt[ok]
        bary[flat] = np.column_stack([b0[ok], b1[ok], b2[ok]])
        start = stop
    return tri, bary


def _snap(solid, P):
    """Points pushed onto the solid's analytic surface (along its own radial direction)."""
    kind = solid["type"]
    if kind == "capsule":
        a, b, r = np.asarray(solid["a"], float), np.asarray(solid["b"], float), float(solid["radius"])
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
        q = a + t[:, None] * ab
        return q + r * _norm_rows(P - q)
    if kind == "ellipsoid":
        c, A, rr = np.asarray(solid["centre"], float), np.asarray(solid["axes"], float), np.asarray(solid["radii"], float)
        q = ((P - c) @ A.T) / rr
        return c + (rr * _norm_rows(q)) @ A
    return P


# =============================================================== bake

def _check_camera(camera):
    R, c = getattr(camera, "R", None), getattr(camera, "c", None)
    if R is None or c is None or not callable(getattr(camera, "project", None)) \
            or not callable(getattr(camera, "unproject", None)) or not callable(getattr(camera, "view", None)):
        raise ValueError("camera must be a 3D scene_nd Camera (nd.Camera or nd.Camera.look_at; a Chain or a "
                         f"composite view has no single line of sight per pixel), got {type(camera).__name__}")
    R, c = np.asarray(R, dtype=float), np.asarray(c, dtype=float)
    if R.shape != (3, 3) or c.shape != (3,):
        raise ValueError(f"camera must be a 3D camera (R 3 x 3, c of 3); got R {R.shape}, c {c.shape}")
    return R, c


def _image(img, what, channels):
    try:
        a = np.asarray(img)
    except Exception:
        raise ValueError(f"{what} must be an array") from None
    if a.ndim != 3 or a.shape[2] not in channels or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"{what} must be an (H, W, {' or '.join(str(c) for c in channels)}) array "
                         f"at least 2 x 2, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a[..., :3].astype(np.float64) / 255.0
    if not np.issubdtype(a.dtype, np.number) or a.dtype == np.bool_:
        raise ValueError(f"{what} must be uint8 or float, got {a.dtype}")
    return a[..., :3].astype(np.float64)


def _bilinear(img, x, y):
    """img (H, W, k) sampled at pixel-centre coordinates x, y (x = 0: column 0's centre), clamped."""
    H, W = img.shape[:2]
    x = np.clip(x, 0.0, W - 1.0)
    y = np.clip(y, 0.0, H - 1.0)
    x0 = np.minimum(np.floor(x).astype(np.int64), W - 2)
    y0 = np.minimum(np.floor(y).astype(np.int64), H - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def _dilate(arrays, have, allowed, n):
    """Grow the texels `have` by up to n rings into `allowed`, copying the first neighbour's values."""
    have = have.copy()
    grown = np.zeros_like(have)
    S0, S1 = have.shape
    offs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for _ in range(n):
        new = np.zeros_like(have)
        for dy, dx in offs:
            src = np.zeros_like(have)
            ys, yd = (slice(0, S0 - dy), slice(dy, S0)) if dy >= 0 else (slice(-dy, S0), slice(0, S0 + dy))
            xs, xd = (slice(0, S1 - dx), slice(dx, S1)) if dx >= 0 else (slice(-dx, S1), slice(0, S1 + dx))
            src[yd, xd] = have[ys, xs]
            take = src & ~have & ~new & allowed
            if take.any():
                for arr in arrays:
                    sh_ = np.zeros_like(arr)
                    sh_[yd, xd] = arr[ys, xs]
                    arr[take] = sh_[take]
                new |= take
        if not new.any():
            break
        have |= new
        grown |= new
    return grown


def bake(mesh, image, camera, size=1024, normals=None, solids=None, fill="mirror", mask=None):
    """Base colour (and normal map) textures of the mesh from one picture (see the module docstring)."""
    V, F = _check_mesh(mesh)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.dtype != np.bool_:
            raise ValueError(f"mask must be an (H, W) bool array (True = the figure), got {mask.dtype} {mask.shape}")
    img = _image(image, "image", (3, 4))
    if not np.all(np.isfinite(img)):
        raise ValueError("image must be finite (no NaN or inf)")
    R, eye = _check_camera(camera)
    if not _is_int(size) or not 16 <= size <= 8192:
        raise ValueError(f"size must be an integer from 16 to 8192 (texels per side), got {size!r}")
    size = int(size)
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {', '.join(FILLS)}, got {fill!r}")
    nimg = None
    if normals is not None:
        nimg = _image(normals, "normals", (3,))
    if solids is not None and (isinstance(solids, dict) or not isinstance(solids, (list, tuple))):
        raise ValueError("solids must be a LIST of extra occluder solids (scene_solid dicts), or None")
    occl = list(mesh["solids"]) + list(solids or [])
    ss.raycast(occl, np.zeros(3), [0.0, 0.0, 1.0])                    # validate the occluders
    Himg, Wimg = img.shape[:2]
    csize = getattr(camera, "size", None)
    pw, ph = (float(csize[0]), float(csize[1])) if csize is not None else (float(Wimg), float(Himg))

    uv = np.asarray(mesh["uvs"], dtype=float)
    Nv = np.asarray(mesh["normals"], dtype=float)
    Tv = np.asarray(mesh["tangents"], dtype=float)
    vpart = np.asarray(mesh["part"])
    parts = list(mesh["parts"])
    tri, bary = _raster(uv, F, size)
    cov = np.nonzero(tri >= 0)[0]
    ft = F[tri[cov]]
    b = bary[cov]
    P = np.einsum("ki,kij->kj", b, V[ft])
    Nn = _norm_rows(np.einsum("ki,kij->kj", b, Nv[ft]))
    Tt = np.einsum("ki,kij->kj", b, Tv[ft][..., :3])
    wsign = np.where(Tv[ft[:, 0], 3] < 0, -1.0, 1.0)
    Tt = _norm_rows(Tt - np.einsum("ij,ij->i", Tt, Nn)[:, None] * Nn)
    Bt = np.cross(Nn, Tt) * wsign[:, None]
    owner = vpart[ft[:, 0]]
    sol = mesh["solids"]
    for i in np.unique(owner):
        sel = owner == i
        P[sel] = _snap(sol[i], P[sel])

    # (a) inside the picture, (b) facing, (c) unoccluded
    with np.errstate(all="ignore"):
        v = camera.view(P)
        px = np.asarray(v["px"], dtype=float)
        ok = np.asarray(v["valid"], dtype=bool) & np.all(np.isfinite(px), axis=1)
        ok &= (px[:, 0] >= 0) & (px[:, 0] <= pw) & (px[:, 1] >= 0) & (px[:, 1] <= ph)
    seen_k = np.zeros(len(cov), dtype=bool)
    sel = np.nonzero(ok)[0]
    if len(sel):
        with np.errstate(all="ignore"):
            O, D = camera.unproject(px[sel])
        O, D = np.asarray(O, dtype=float).reshape(-1, 3), _norm_rows(np.asarray(D, dtype=float).reshape(-1, 3))
        face = -np.einsum("ij,ij->i", Nn[sel], D) > FACING_MIN_COS
        good = face & np.all(np.isfinite(D), axis=1) & np.all(np.isfinite(O), axis=1)
        s2 = sel[good]
        if len(s2):
            O2, D2 = O[good], D[good]
            tp = np.einsum("ij,ij->i", P[s2] - O2, D2)
            hit = ss.raycast(occl, O2, D2)
            vis = (tp > 0) & (hit["t"] >= tp * (1.0 - VISIBLE_TOL) - 1e-12)
            seen_k[s2[vis]] = True
    if mask is not None:                                # (d) the picture shows the FIGURE there, not what is behind
        Hm, Wm = mask.shape
        sk0 = np.nonzero(seen_k)[0]
        mc = np.clip((px[sk0, 0] * (Wm / pw)).astype(np.int64), 0, Wm - 1)
        mr = np.clip((px[sk0, 1] * (Hm / ph)).astype(np.int64), 0, Hm - 1)
        seen_k[sk0[~mask[mr, mc]]] = False
    sk = np.nonzero(seen_k)[0]
    col = np.zeros((len(cov), 3))
    if len(sk):
        col[sk] = _bilinear(img, px[sk, 0] * (Wimg / pw) - 0.5, px[sk, 1] * (Himg / ph) - 0.5)
    nrm_t = np.tile([0.0, 0.0, 1.0], (len(cov), 1))
    if nimg is not None and len(sk):
        Hn, Wn = nimg.shape[:2]
        nc = _bilinear(nimg, px[sk, 0] * (Wn / pw) - 0.5, px[sk, 1] * (Hn / ph) - 0.5)
        nw = _norm_rows(nc @ R)
        fin = np.all(np.isfinite(nw), axis=1) & (np.linalg.norm(nw, axis=1) > 0.5)
        k = sk[fin]
        nw = nw[fin]
        nrm_t[k] = np.column_stack([np.einsum("ij,ij->i", nw, Tt[k]), np.einsum("ij,ij->i", nw, Bt[k]),
                                    np.einsum("ij,ij->i", nw, Nn[k])])

    # fill
    src = np.full(len(cov), _SRC["unfilled"], dtype=np.uint8)
    src[seen_k] = _SRC["seen"]
    filled = {"mirror_twin": 0, "mirror_self": 0, "part_mean": 0, "figure_mean": 0, "grey": 0}
    grid_owner = np.full(size * size, -1, dtype=np.int64)
    grid_owner[cov] = owner
    grid_seen = np.zeros(size * size, dtype=bool)
    grid_seen[cov] = seen_k
    grid_col = np.zeros((size * size, 3))
    grid_col[cov] = col
    xs_all, ys_all = cov % size, cov // size
    if fill != "none":
        fig_mean = col[seen_k].mean(axis=0) if seen_k.any() else None
        types = [s.get("type") for s in sol]
        for i in range(len(parts)):
            mine = np.nonzero((owner == i) & ~seen_k)[0]
            if len(mine) == 0:
                continue
            u0, v0, u1, v1 = mesh["charts"][i]["uv"]
            s = ((xs_all[mine] + 0.5) / size - u0) / max(u1 - u0, 1e-12)
            t = ((ys_all[mine] + 0.5) / size - v0) / max(v1 - v0, 1e-12)
            todo = np.ones(len(mine), dtype=bool)
            steps = []
            if fill == "mirror" and types[i] != "box":
                tw = _twin(parts[i])
                if tw in parts and types[parts.index(tw)] != "box":
                    steps.append(("mirror_twin", parts.index(tw), 1.0 - s))
                steps.append(("mirror_self", i, np.mod(0.5 - s, 1.0)))
            for label, j, s2_ in steps:
                cu0, cv0, cu1, cv1 = mesh["charts"][j]["uv"]
                gx = np.clip(np.floor((cu0 + s2_ * (cu1 - cu0)) * size), 0, size - 1).astype(np.int64)
                gy = np.clip(np.floor((cv0 + t * (cv1 - cv0)) * size), 0, size - 1).astype(np.int64)
                g = gy * size + gx
                hit = todo & grid_seen[g] & (grid_owner[g] == j)
                col[mine[hit]] = grid_col[g[hit]]
                src[mine[hit]] = _SRC[label]
                filled[label] += int(hit.sum())
                todo &= ~hit
            pm = seen_k & (owner == i)
            for label, value in (("part_mean", col[pm].mean(axis=0) if pm.any() else None),
                                 ("figure_mean", fig_mean), ("grey", np.array([0.5, 0.5, 0.5]))):
                if value is None or not todo.any():
                    continue
                col[mine[todo]] = value
                src[mine[todo]] = _SRC[label]
                filled[label] += int(todo.sum())
                todo[:] = False

    base = np.zeros((size * size, 3))
    base[cov] = col
    nmap = np.tile([0.0, 0.0, 1.0], (size * size, 1))
    nmap[cov] = nrm_t
    source = np.zeros(size * size, dtype=np.uint8)
    source[cov] = src
    if fill == "none":
        base[cov[~seen_k]] = 0.0
    alpha = np.zeros(size * size, dtype=bool)
    alpha[cov[seen_k] if fill == "none" else cov] = True
    covered = np.zeros(size * size, dtype=bool)
    covered[cov] = True
    base, nmap = base.reshape(size, size, 3), nmap.reshape(size, size, 3)
    n_dil = max(1, int(round(DILATE_TEXELS * size / ATLAS_REF)))
    grown = _dilate([base, nmap], alpha.reshape(size, size), ~covered.reshape(size, size), n_dil)
    source = source.reshape(size, size)
    source[grown] = _SRC["dilated"]
    points = np.full((size * size, 3), np.nan, dtype=np.float32)
    points[cov] = P
    chart = np.full(size * size, -1, dtype=np.int16)
    chart[cov] = owner
    by_part = {}
    for name in parts:
        if name not in by_part:
            sel_p = np.isin(owner, [j for j, nm in enumerate(parts) if nm == name])
            by_part[name] = float(seen_k[sel_p].mean()) if sel_p.any() else 0.0
    nm8 = np.clip(np.round((_norm_rows(nmap.reshape(-1, 3)) * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    seen_grid = grid_seen.reshape(size, size)
    return {"base_color": np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8),
            "alpha": np.where(alpha, 255, 0).astype(np.uint8).reshape(size, size),
            "normal": nm8.reshape(size, size, 3),
            "seen": seen_grid,
            "coverage": {"texels": int(len(cov)), "seen": int(seen_k.sum()),
                         "share": float(seen_k.mean()) if len(cov) else 0.0, "by_part": by_part},
            "filled": filled,
            "points": points.reshape(size, size, 3), "chart": chart.reshape(size, size), "source": source}


# =============================================================== PNG

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png_bytes(array):
    """An 8-bit PNG of an (H, W), (H, W, 3) or (H, W, 4) uint8 array (see the module docstring)."""
    a = np.asarray(array)
    if a.dtype != np.uint8:
        raise ValueError(f"png_bytes needs a uint8 array, got {a.dtype} (scale and convert first)")
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4) or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"png_bytes needs an (H, W) gray, (H, W, 3) RGB or (H, W, 4) RGBA array, got shape {np.shape(array)}")
    H, W, C = a.shape
    ctype = {1: 0, 3: 2, 4: 6}[C]
    rows = np.ascontiguousarray(a).reshape(H, W * C)
    filt = rows.copy()
    filt[:, C:] = rows[:, C:] - rows[:, :-C]           # Sub filter (uint8 wraps modulo 256)
    raw = np.hstack([np.ones((H, 1), dtype=np.uint8), filt]).tobytes()
    ihdr = struct.pack(">IIBBBBB", W, H, 8, ctype, 0, 0, 0)
    return _PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(data):
    """Decode an 8-bit non-interlaced gray / gray+alpha / RGB / RGBA PNG (see the module docstring)."""
    if isinstance(data, (str, os.PathLike)):
        with open(data, "rb") as fh:
            data = fh.read()
    data = bytes(data)
    if data[:8] != _PNG_SIG:
        raise ValueError("not a PNG (bad signature)")
    pos, ihdr, idat = 8, None, []
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I", data[pos:pos + 4])[0], data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        crc = data[pos + 8 + n:pos + 12 + n]
        if len(body) != n or len(crc) != 4:
            raise ValueError("truncated PNG")
        if struct.unpack(">I", crc)[0] != (zlib.crc32(kind + body) & 0xFFFFFFFF):
            raise ValueError(f"PNG chunk {kind.decode('latin-1')!r} has a bad CRC")
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    if ihdr is None or not idat:
        raise ValueError("PNG without IHDR or IDAT")
    W, H, depth, ctype, _comp, _filt, inter = ihdr
    C = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if depth != 8 or C is None or inter != 0:
        raise ValueError(f"read_png reads 8-bit non-interlaced gray, gray+alpha, RGB or RGBA PNGs; this one has "
                         f"bit depth {depth}, colour type {ctype}, interlace {inter}")
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), dtype=np.uint8)
    stride = W * C
    if raw.size != H * (stride + 1):
        raise ValueError("PNG image data has the wrong length")
    raw = raw.reshape(H, stride + 1)
    out = np.zeros((H, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int64)
    for y in range(H):
        f, line = int(raw[y, 0]), raw[y, 1:].astype(np.int64)
        if f == 0:
            cur = line
        elif f == 1:
            cur = np.cumsum(line.reshape(W, C), axis=0).reshape(-1) & 255
        elif f == 2:
            cur = (line + prev) & 255
        elif f in (3, 4):
            cur = line.copy()
            lst, pv = cur.tolist(), prev.tolist()
            for i in range(stride):
                a = lst[i - C] if i >= C else 0
                if f == 3:
                    lst[i] = (lst[i] + ((a + pv[i]) >> 1)) & 255
                else:
                    c = pv[i - C] if i >= C else 0
                    lst[i] = (lst[i] + _paeth(a, pv[i], c)) & 255
            cur = np.array(lst, dtype=np.int64)
        else:
            raise ValueError(f"PNG row {y} has an unknown filter type {f}")
        out[y] = cur
        prev = cur
    img = out.reshape(H, W, C)
    return img[:, :, 0] if C == 1 else img


# =============================================================== OBJ / STL

def _vertex_colours(colours, n):
    if colours is None:
        return None
    c = np.asarray(colours)
    if c.dtype != np.uint8 or c.ndim != 2 or c.shape != (n, 4):
        raise ValueError(f"colours must be (n, 4) uint8 RGBA for the mesh's {n} vertices (scene_bake), "
                         f"got {c.dtype} {c.shape}")
    return c


def to_obj(mesh, path, textures=None, name="figure", colours=None):
    """OBJ + MTL + PNGs (see the module docstring). colours: (n, 4) uint8 per vertex, written as the common
    `v x y z r g b` extension (0..1; alpha is not carried), which Blender, MeshLab and most readers take."""
    V, F = _check_mesh(mesh)
    colours = _vertex_colours(colours, len(V))
    if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
        raise ValueError(f"name must be a non-empty string without spaces, got {name!r}")
    if textures is not None and not isinstance(textures, dict):
        raise ValueError("textures must be a bake() result (a dict with base_color / normal) or None")
    path = os.fspath(path)
    stem, _ = os.path.splitext(path)
    base = os.path.basename(stem)
    mtl = stem + ".mtl"
    written = []
    maps = {}
    if textures is not None:
        for key, suffix in (("base_color", "_base_color.png"), ("normal", "_normal.png")):
            if textures.get(key) is not None:
                p = stem + suffix
                with open(p, "wb") as fh:
                    fh.write(png_bytes(np.asarray(textures[key])))
                maps[key] = os.path.basename(p)
                written.append(p)
    lines = [f"# {GENERATOR}", "# material for the OBJ beside it", f"newmtl {name}",
             "Ka 0 0 0", "Ks 0 0 0", "Ns 10", "d 1", "illum 1"]
    lines.append("Kd 1 1 1" if "base_color" in maps else "Kd 0.6 0.6 0.6")
    if "base_color" in maps:
        lines.append(f"map_Kd {maps['base_color']}")
    if "normal" in maps:
        lines.append("# tangent-space normal map, glTF / OpenGL convention (green up)")
        lines.append(f"norm {maps['normal']}")
        lines.append(f"map_Bump {maps['normal']}")
    with open(mtl, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    uv = np.asarray(mesh["uvs"], dtype=float)
    Nn = np.asarray(mesh["normals"], dtype=float)
    out = [f"# {GENERATOR}", "# metres, y up; vt v is OBJ's (0 at the bottom of the image): 1 - glTF v",
           f"mtllib {os.path.basename(mtl)}", f"o {name}"]
    if colours is None:
        out += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
    else:
        rgb = colours[:, :3].astype(np.float64) / 255.0
        out += [f"v {x:.9g} {y:.9g} {z:.9g} {r:.4g} {g:.4g} {b:.4g}" for (x, y, z), (r, g, b) in zip(V, rgb)]
    out += [f"vt {u:.9g} {1.0 - w:.9g}" for u, w in uv]
    out += [f"vn {x:.7g} {y:.7g} {z:.7g}" for x, y, z in Nn]
    out.append(f"usemtl {name}")
    for i, (f0, nfc) in enumerate(mesh["shells"]):
        out.append(f"g {str(mesh['parts'][i]).replace(' ', '_')}")
        for a, b, c in F[f0:f0 + nfc] + 1:
            out.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return [path, mtl] + written


def to_stl(mesh, path, scale=1000.0, weld_positions=True):
    """Binary STL, metres x scale (see the module docstring)."""
    V, F = _check_mesh(mesh)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive number (1000 = metres to millimetres), got {scale!r}")
    if weld_positions:
        V, F = weld(mesh)
    P = V * float(scale)
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    n = _norm_rows(np.cross(p1 - p0, p2 - p0))
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    rec["n"] = n
    rec["v"] = np.stack([p0, p1, p2], axis=1)
    header = (GENERATOR + " binary STL, millimetres x scale/1000").encode("ascii")[:80].ljust(80, b" ")
    path = os.fspath(path)
    with open(path, "wb") as fh:
        fh.write(header + struct.pack("<I", len(F)) + rec.tobytes())
    return {"path": path, "triangles": int(len(F)),
            "bounds_mm": [P.min(axis=0).tolist(), P.max(axis=0).tolist()] if len(P) else [[0.0] * 3, [0.0] * 3]}


# =============================================================== GLB

_FLOAT, _UBYTE, _USHORT, _UINT = 5126, 5121, 5123, 5125
_CTYPE = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class _Bin:
    def __init__(self):
        self.parts, self.length, self.views, self.accessors = [], 0, [], []

    def view(self, data, target=None):
        pad = (-self.length) % 4
        if pad:
            self.parts.append(b"\x00" * pad)
            self.length += pad
        v = {"buffer": 0, "byteOffset": self.length, "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        self.parts.append(data)
        self.length += len(data)
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, kind, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr, dtype=_CTYPE[ctype])
        bv = self.view(arr.tobytes(), target)
        flat = arr.reshape(len(arr), -1)
        acc = {"bufferView": bv, "componentType": ctype, "count": int(len(arr)), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            conv = float if ctype == _FLOAT else int
            acc["min"] = [conv(x) for x in flat.min(axis=0)]
            acc["max"] = [conv(x) for x in flat.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _skin_positions(mesh, joints):
    J = {}
    for k, v in joints.items():
        if v is None:
            continue
        try:
            a = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"skeleton joint {k!r} must be 3 numbers [x, y, z], got {v!r}") from None
        if a.shape != (3,):
            raise ValueError(f"skeleton joint {k!r} must be 3 numbers [x, y, z], got shape {a.shape}")
        if np.all(np.isfinite(a)):
            J[k] = a
    pos = {}
    hips = [J[k] for k in ("l_hip", "r_hip") if k in J]
    if hips:
        pos["pelvis"] = np.mean(hips, axis=0)
    else:
        tr = [s for s in mesh["solids"] if s.get("part") == "trunk" and s.get("type") == "ellipsoid"]
        pos["pelvis"] = np.asarray(tr[0]["centre"], float) if tr else \
            (np.mean(list(J.values()), axis=0) if J else np.zeros(3))
    for name in SKIN_JOINTS[1:]:
        p = None
        if name == "trunk":
            p = pos["pelvis"]
        elif name == "head":
            nk = [s for s in mesh["solids"] if s.get("part") == "neck" and s.get("type") == "capsule"]
            p = np.asarray(nk[0]["b"], float) if nk else J.get("neck")
        else:
            p = J.get(_SKIN_AT[name])
        pos[name] = np.asarray(p, float) if p is not None else pos[SKIN_PARENT[name]]
    return pos


def to_glb(mesh, path, textures=None, name="figure", skeleton=None, y_up=True, colours=None):
    """A glTF 2.0 binary of the mesh, its textures and optionally a rigid skin (see the module docstring).
    colours: (n, 4) uint8 RGBA per vertex (scene_bake's COLOR_0), written as the glTF COLOR_0 attribute
    (normalized unsigned bytes), which a viewer multiplies into the material's base colour."""
    V, F = _check_mesh(mesh)
    colours = _vertex_colours(colours, len(V))
    if y_up is not True:
        raise ValueError("y_up must be True: scene_nd's world is right-handed, y up, metres, which is glTF's own "
                         "frame, so no axis change is needed (and none other is offered)")
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if textures is not None and not isinstance(textures, dict):
        raise ValueError("textures must be a bake() result (a dict with base_color / normal) or None")
    if skeleton is not None and (not isinstance(skeleton, dict) or not isinstance(skeleton.get("joints"), dict)):
        raise ValueError("skeleton must be {'joints': {body-18 joint name: [x, y, z]}} or None")
    bn = _Bin()
    attrs = {"POSITION": bn.accessor(V, _FLOAT, "VEC3", 34962, minmax=True),
             "NORMAL": bn.accessor(mesh["normals"], _FLOAT, "VEC3", 34962),
             "TANGENT": bn.accessor(mesh["tangents"], _FLOAT, "VEC4", 34962),
             "TEXCOORD_0": bn.accessor(mesh["uvs"], _FLOAT, "VEC2", 34962)}
    if colours is not None:
        attrs["COLOR_0"] = bn.accessor(colours, _UBYTE, "VEC4", 34962, normalized=True)
    nodes, skins = [], []
    skinned = skeleton is not None
    if skinned:
        pos = _skin_positions(mesh, skeleton["joints"])
        jidx = {n: i for i, n in enumerate(SKIN_JOINTS)}
        pidx = [jidx.get(p, 0) for p in mesh["parts"]]
        if skeleton.get("weights") is not None:
            # smooth skin (scene_rig.top4): joint indices into SKIN_JOINTS and their weights, four per vertex
            vj, vw = skeleton["weights"]
            vj, vw = np.asarray(vj, dtype=np.uint8), np.asarray(vw, dtype=np.float32)
            if vj.shape != (len(V), 4) or vw.shape != (len(V), 4) or int(vj.max()) >= len(SKIN_JOINTS):
                raise ValueError("skeleton['weights'] must be (joints (n, 4) < len(SKIN_JOINTS), weights (n, 4)) "
                                 "for the mesh's n vertices (scene_rig.top4)")
            if not np.allclose(vw.sum(axis=1), 1.0, atol=1e-3):
                raise ValueError("skeleton['weights']: each vertex's four weights must sum to 1")
        else:
            vj = np.zeros((len(V), 4), dtype=np.uint8)
            vj[:, 0] = np.asarray(pidx, dtype=np.int64)[np.asarray(mesh["part"])]
            vw = np.zeros((len(V), 4), dtype=np.float32)
            vw[:, 0] = 1.0
        attrs["JOINTS_0"] = bn.accessor(vj, _UBYTE, "VEC4", 34962)
        attrs["WEIGHTS_0"] = bn.accessor(vw, _FLOAT, "VEC4", 34962)
    idx_type = _USHORT if len(V) <= 65535 else _UINT
    indices = bn.accessor(F.reshape(-1), idx_type, "SCALAR", 34963)
    images, texs, mat = [], [], {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                                                      "metallicFactor": 0.0,
                                                                      "roughnessFactor": 0.8}}
    for key in ("base_color", "normal"):
        if textures is not None and textures.get(key) is not None:
            arr = np.asarray(textures[key])
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"textures[{key!r}] must be an (S, S, 3) uint8 image (a bake() result)")
            images.append({"bufferView": bn.view(png_bytes(arr)), "mimeType": "image/png", "name": f"{name}_{key}"})
            texs.append({"sampler": 0, "source": len(images) - 1})
            if key == "base_color":
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(texs) - 1, "texCoord": 0}
            else:
                mat["normalTexture"] = {"index": len(texs) - 1, "texCoord": 0, "scale": 1.0}
    prim = {"attributes": attrs, "indices": indices, "material": 0, "mode": 4}
    mesh_node = {"name": name, "mesh": 0}
    nodes.append(mesh_node)
    scene_nodes = [0]
    if skinned:
        first = len(nodes)
        for jn in SKIN_JOINTS:
            par = SKIN_PARENT[jn]
            off = pos[jn] - (pos[par] if par else np.zeros(3))
            nodes.append({"name": jn, "translation": [float(x) for x in off]})
        for jn in SKIN_JOINTS:
            kids = [first + i for i, c in enumerate(SKIN_JOINTS) if SKIN_PARENT[c] == jn]
            if kids:
                nodes[first + SKIN_JOINTS.index(jn)]["children"] = kids
        ibm = np.zeros((len(SKIN_JOINTS), 16), dtype=np.float32)
        for i, jn in enumerate(SKIN_JOINTS):
            M = np.eye(4)
            M[:3, 3] = -pos[jn]
            ibm[i] = M.T.reshape(-1)                   # column-major
        skins.append({"name": f"{name}_skin", "joints": [first + i for i in range(len(SKIN_JOINTS))],
                      "skeleton": first, "inverseBindMatrices": bn.accessor(ibm, _FLOAT, "MAT4")})
        mesh_node["skin"] = 0
        scene_nodes.append(first)
    gl = {"asset": {"version": "2.0", "generator": GENERATOR},
          "scene": 0, "scenes": [{"name": name, "nodes": scene_nodes}], "nodes": nodes,
          "meshes": [{"name": name, "primitives": [prim], "extras": {"parts": list(mesh["parts"])}}],
          "materials": [mat], "accessors": bn.accessors, "bufferViews": bn.views,
          "buffers": [{"byteLength": 0}]}
    if images:
        gl["images"], gl["textures"] = images, texs
        gl["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    if skins:
        gl["skins"] = skins
    binb = b"".join(bn.parts)
    binb += b"\x00" * ((-len(binb)) % 4)
    gl["buffers"][0]["byteLength"] = len(binb)
    js = json.dumps(gl, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binb)
    blob = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binb), 0x004E4942) + binb)
    path = os.fspath(path)
    with open(path, "wb") as fh:
        fh.write(blob)
    return {"path": path, "bytes": len(blob), "vertices": int(len(V)), "triangles": int(len(F)), "skinned": skinned}


def read_glb(path_or_bytes):
    """Parse a GLB: {"json", "bin", "accessor"} (see the module docstring)."""
    if isinstance(path_or_bytes, (str, os.PathLike)):
        with open(path_or_bytes, "rb") as fh:
            data = fh.read()
    elif isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        data = bytes(path_or_bytes)
    else:
        raise ValueError("read_glb takes a file path or the GLB's bytes")
    if len(data) < 20:
        raise ValueError("not a GLB: too short")
    magic, version, length = struct.unpack("<III", data[:12])
    if magic != 0x46546C67:
        raise ValueError("not a GLB: the magic is not 'glTF'")
    if version != 2:
        raise ValueError(f"read_glb reads glTF 2 binaries, this is version {version}")
    if length != len(data):
        raise ValueError(f"GLB header says {length} bytes, the data has {len(data)}")
    pos, js, binb = 12, None, b""
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + clen]
        if len(body) != clen:
            raise ValueError("GLB chunk runs past the end of the data")
        if ctype == 0x4E4F534A and js is None:
            js = json.loads(body.decode("utf-8"))
        elif ctype == 0x004E4942 and not binb:
            binb = body
        pos += 8 + clen
    if js is None:
        raise ValueError("GLB without a JSON chunk")

    def accessor(i):
        accs = js.get("accessors", [])
        if not _is_int(i) or not 0 <= i < len(accs):
            raise ValueError(f"accessor index must be 0..{len(accs) - 1}, got {i!r}")
        acc = accs[i]
        if "sparse" in acc:
            raise ValueError(f"accessor {i} is sparse; read_glb does not read sparse accessors")
        ct, kind, count = acc.get("componentType"), acc.get("type"), int(acc.get("count", 0))
        if ct not in _CTYPE or kind not in _NCOMP:
            raise ValueError(f"accessor {i}: componentType {ct} / type {kind} not understood "
                             f"(component types {sorted(_CTYPE)}, types {', '.join(_NCOMP)})")
        dt = np.dtype(_CTYPE[ct])
        if "bufferView" not in acc:
            shape = (count,) if kind == "SCALAR" else (count, _NCOMP[kind])
            return np.zeros(shape, dtype=dt)
        bv = js["bufferViews"][acc["bufferView"]]
        if bv.get("buffer", 0) != 0 or "uri" in js["buffers"][bv.get("buffer", 0)]:
            raise ValueError(f"accessor {i}: its data is in an external buffer; read_glb reads the GLB's own BIN chunk")
        isz = dt.itemsize
        if kind.startswith("MAT"):
            k = int(kind[3])
            colb = k * isz + ((-(k * isz)) % 4)        # matrix columns are 4-byte aligned
            elem = k * colb
        else:
            k, colb, elem = _NCOMP[kind], None, _NCOMP[kind] * isz
        stride = int(bv.get("byteStride", elem) or elem)
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        end = int(bv.get("byteOffset", 0)) + int(bv["byteLength"])
        if count and (off + (count - 1) * stride + elem > end or end > len(binb)):
            raise ValueError(f"accessor {i} runs past the end of its bufferView or of the BIN chunk")
        if count == 0:
            return np.zeros((0,) if kind == "SCALAR" else (0, k), dtype=dt)
        if colb is None:
            arr = np.ndarray((count, k), dtype=dt, buffer=binb, offset=off, strides=(stride, isz)).copy()
            return arr[:, 0] if kind == "SCALAR" else arr
        arr = np.ndarray((count, k, k), dtype=dt, buffer=binb, offset=off, strides=(stride, colb, isz)).copy()
        return np.transpose(arr, (0, 2, 1)).copy()      # [col][row] -> M[row][col]

    return {"json": js, "bin": binb, "accessor": accessor}
