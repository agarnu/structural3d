# References

The methods and published values this library builds on. If your work relies on one of these parts,
cite the source as well as the library (`CITATION.cff`).

Each entry was checked against its published record on 2026-12-01 (author list, title, venue,
volume, pages, identifier). Where a check could only reach a secondary listing of the record, or
where the library's own use of a source is narrower than the source, that is said beside it.

## Geometry and cameras

| Where in the library | Source |
|---|---|
| `scene_nd.vanishing`, `scene_lines`: a camera from vanishing points; two perpendicular directions vanishing at v1, v2 satisfy (v1 − c)·(v2 − c) = −f² | B. Caprile and V. Torre, "Using vanishing points for camera calibration", *International Journal of Computer Vision* 4(2):127–139, 1990. doi:10.1007/BF00127813 |
| `scene_nd.vanishing`: the image of the absolute conic, calibration from vanishing points | R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004, chapter 8 ("More Single View Geometry"), §8.5–8.6 (chapter 7 in the first edition) |
| `scene_nd.lens`: a central camera as a direction followed by a lens mapping | C. Geyer and K. Daniilidis, "A unifying theory for central panoramic systems and practical implications", *ECCV 2000*, LNCS 1843, pp. 445–461. (Some indexes print the title's last word as "applications".) |
| `scene_nd.lens`: the unified camera model (`ucm`) | C. Mei and P. Rives, "Single view point omnidirectional camera calibration from planar grids", *IEEE ICRA 2007*, pp. 3945–3950. doi:10.1109/ROBOT.2007.364084 |
| `scene_nd.lens`: the Pannini projection (`panini`) | named after the eighteenth-century painter of vedute Giovanni Paolo Pannini; described as a projection by T. K. Sharpless, B. Postle and D. M. German, "Pannini: a new projection for rendering wide angle perspective images", *Computational Aesthetics 2010*, Eurographics, pp. 9–16. doi:10.2312/COMPAESTH/COMPAESTH10/009-016 |
| `scene_nd.composite`: several viewpoints in one picture, a camera per thing | M. Agrawala, D. Zorin and T. Munzner, "Artistic multiprojection rendering", *Rendering Techniques 2000* (Eurographics Workshop on Rendering), Springer, pp. 125–136 (record checked through secondary listings) |
| `scene_nd.composite`: several viewpoints in one picture, a camera per region | A. Agarwala, M. Dontcheva, M. Agrawala, S. Drucker, A. Colburn, B. Curless, D. Salesin and M. Cohen, "Photographing long scenes with multi-viewpoint panoramas", *ACM Transactions on Graphics* 25(3):853–861, 2006 (SIGGRAPH 2006). doi:10.1145/1141911.1141966 |
| `scene_nd.measure`: the best rotation between two point sets | W. Kabsch, "A solution for the best rotation to relate two sets of vectors", *Acta Crystallographica* A32:922–923, 1976. doi:10.1107/S0567739476001873 |
| `scene_nd.measure`: the same, with scale, by SVD | S. Umeyama, "Least-squares estimation of transformation parameters between two point patterns", *IEEE Transactions on Pattern Analysis and Machine Intelligence* 13(4):376–380, 1991. doi:10.1109/34.88573 |
| `scene_camera`, `scene_lines`, `scene_surfaces`: robust fits that ignore outliers | M. A. Fischler and R. C. Bolles, "Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography", *Communications of the ACM* 24(6):381–395, 1981. doi:10.1145/358669.358692 |

## Surfaces and meshes

| Where in the library | Source |
|---|---|
| `scene_weld`: one closed surface from the solids' signed distance, a vertex per grid cell | S. F. F. Gibson, "Constrained elastic surface nets: generating smooth surfaces from binary segmented data", *MICCAI 1998*, LNCS 1496, pp. 888–898. doi:10.1007/BFb0056277 |
| `scene_weld`: each vertex kept inside its own cell | T. Ju, F. Losasso, S. Schaefer and J. Warren, "Dual contouring of Hermite data", *ACM Transactions on Graphics* 21(3):339–346, 2002 (SIGGRAPH 2002). doi:10.1145/566654.566586 |

## The human figure

| Where in the library | Source |
|---|---|
| `scene_nd.shapes`, `scene_lift`: the average figure's joint heights and limb lengths as fractions of stature | R. Drillis and R. Contini, "Body segment parameters", Technical Report 1166-03, School of Engineering and Science, New York University, 1966; as tabulated in D. A. Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed., Wiley, 2009, chapter 4 ("Anthropometry"). The ten values were checked against reproductions of Winter's table, to 0.002 of stature; the 1966 report itself was not consulted |
| `scene_solid`, `scene_fit`: limb girths of the mannequin's solids | general proportions of a typical adult, **not taken from a published table**. The code says so; treat them as an approximation |
| joint names: the eighteen BODY-18 keypoints | OpenPose's 18-keypoint body model, which OpenPose calls COCO (`COCO_18`): Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei and Y. Sheikh, "OpenPose: realtime multi-person 2D pose estimation using part affinity fields", *IEEE TPAMI* 43(1):172–186, 2021, doi:10.1109/TPAMI.2019.2929257; first published as Z. Cao, T. Simon, S.-E. Wei and Y. Sheikh, "Realtime multi-person 2D pose estimation using part affinity fields", *CVPR 2017*, pp. 7291–7299 |

## Models whose output it reads (none is included)

| Input | Source |
|---|---|
| a metric point map in the camera's frame | R. Wang et al., "MoGe: unlocking accurate monocular geometry estimation for open-domain images with optimal training supervision", *CVPR 2025*, arXiv:2410.19115; and R. Wang et al., "MoGe-2: accurate monocular geometry with metric scale and sharp details", arXiv:2507.02546. The library was measured against MoGe-2's output |
| relative depth | L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, "Depth Anything V2", *NeurIPS 2024*, arXiv:2406.09414 |
| line segments | R. Grompone von Gioi, J. Jakubowicz, J.-M. Morel and G. Randall, "LSD: a fast line segment detector with a false detection control", *IEEE TPAMI* 32(4):722–732, 2010, doi:10.1109/TPAMI.2008.300; and "LSD: a line segment detector", *Image Processing On Line* 2:35–55, 2012, doi:10.5201/ipol.2012.gjmr-lsd |
| the box layout a MOSS-Image page takes (`moss_layout`) | MOSI.AI (OpenMOSS), "MOSS-Image technical report", arXiv:2610.23374, 2026; the layout string follows the project's own prompt compiler (github.com/OpenMOSS/MOSS-Image) |
