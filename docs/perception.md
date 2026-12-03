# Perception: what you hand the library

The library runs no model. To go from a picture to a scene, run a pose detector (and, if you can, a
geometry model) yourself and pass what they found. This page is the exact form of each input.

## The picture's frame

Pixels. `x` grows to the right, `y` grows **down**, the origin is the top-left corner. `size` is
always `[width, height]`.

## Joints

One object per person:

```json
{"keypoints": {"nose": [418, 287], "neck": [421, 370], "r_shoulder": [354, 359], "l_shoulder": [498, 388]}}
```

The names are the eighteen of the OpenPose body model:
`nose neck r_shoulder r_elbow r_wrist l_shoulder l_elbow l_wrist r_hip r_knee r_ankle l_hip l_knee
l_ankle r_eye l_eye r_ear l_ear`. `l_` and `r_` are the person's own left and right, not the
picture's. Leave out a joint the detector did not find; do not send a zero.

A detector's raw OpenPose-format JSON (a `people` list with `pose_keypoints_2d`) can be passed as
`openpose` instead; joints under a confidence of 0.1 are dropped.

A detector that uses the COCO-17 layout has no `neck`: use the midpoint of the two shoulders.

## Point map

An array of shape `(H, W, 3)`: for each pixel the 3D point it shows, in **metres**, in the
**camera's frame**: `x` to the right, `y` down, `z` forward (away from the camera). `H` and `W`
need not equal the picture's size; the map is taken to cover the whole picture. Pixels with no
reading (sky) are `NaN` or infinite.

Pass it as a `.npy` file, or a `.npz` file holding the array under the name `points`. Arrays are
loaded with pickling disabled.

This is the form the MoGe models give. A map whose `y` grows up (the glTF and OpenGL habit) is
refused with a message saying so.

A metric model's scale is loose on generated pictures: on ten generated pictures of single
standing or seated people, fitted heights came out between 1.3 and 2.6 m. Treat sizes as
relative unless something of known size fixes the scale.

## Relative depth

An array `(H, W)` where a **larger value is nearer**, as most monocular depth models give it. Used
only to choose between the two readings of each limb when there is no point map. Pass it as
`nearness`. A map that looks inverted (larger is farther) is noticed in the clear cases and
reported as a caution; it is not corrected for you.

## Line segments

`[[x0, y0, x1, y1], ...]` in pixels, at least eight, from any line detector. Only straight edges of
built things carry a camera: remove segments inside the boxes of people before passing them.

## What each input buys

| You pass | Camera | Ground | Depth of each limb |
|---|---|---|---|
| joints only | assumed (50 degrees across the longer side) | under the feet | a choice of two; `ambiguous` lists them |
| joints + relative depth | assumed | under the feet | chosen by the depth map where it is clear |
| joints + line segments | from the lines, if they are reliable | under the feet | a choice of two |
| joints + point map | measured | measured (the dominant level surface) | measured at each joint |

On 100 synthetic scenes with known answers, a figure came back with all nine of its segments
within 15 degrees of the truth at the first reading in 3 scenes with joints only, 28 with relative
depth, 69 with a moderately noisy point map, and 74 with a clean one. With joints only, the true
pose was among the first sixteen alternatives in 48 of 64 cases. Without depth, treat the first
reading as one candidate among several.

On ten real generated pictures (a detector's JSON and a MoGe-2 point map, through the
`picture_to_scene` operation): a scene every time; the camera measured and called reliable in
nine; the fitted figure 0.01 to 0.05 of a head off its joints; about six seconds a picture on a
processor, no graphics card; an answer of about 2,800 characters.
