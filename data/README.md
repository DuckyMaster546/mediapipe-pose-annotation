# Processed pose-annotation tables

These two tables come from the original exploration repo,
[TheDhruvJena/MP2_Research](https://github.com/TheDhruvJena/MP2_Research)
(`MP2_Processed.csv` and `MediaPipe_MP2_Processed.csv`, commit `fab45d4`).

| File | Rows | Contents |
| --- | --- | --- |
| `MP2_Processed.csv` | 15,790 | Manual MPII Human Pose keypoints (the paper's "MP2" baseline) |
| `MediaPipe_MP2_Processed.csv` | 15,790 | MediaPipe Pose keypoints for the same images, in the same row order |

Both files share the same schema:

```
,image,X1,Y1,X3,Y2,X5,Y3,...,X31,Y16,act_id
```

* The first (unnamed) column is the saved pandas index.
* `image` is the MPII image filename.
* The 32 coordinate columns hold 16 joints as `(x, y)` pixel coordinates. The original
  notebook named the x columns with odd numbers (`X1, X3, X5, ...`), so the names are
  irregular, but the columns are stored in `x, y` pairs in MPII joint order:

| Pair | MPII joint | MediaPipe source |
| --- | --- | --- |
| 0 | Right ankle | Right ankle |
| 1 | Right knee | Right knee |
| 2 | Right hip | Right hip |
| 3 | Left hip | Left hip |
| 4 | Left knee | Left knee |
| 5 | Left ankle | Left ankle |
| 6 | Pelvis | Left hip (proxy) |
| 7 | Thorax | Right shoulder (proxy) |
| 8 | Upper neck | Nose (upper neck proxy) |
| 9 | Head top | Left ear (head top proxy) |
| 10 | Right wrist | Right wrist |
| 11 | Right elbow | Right elbow |
| 12 | Right shoulder | Right shoulder |
| 13 | Left shoulder | Left shoulder |
| 14 | Left elbow | Left elbow |
| 15 | Left wrist | Left wrist |

* `(0, 0)` in the manual table means the joint was not annotated for that person.
* `act_id` is the MPII activity ID (`-1` when the image has no activity label).

The rows are one person per image: where an image had several annotated people, the
original notebook kept the person whose keypoints were closest to the MediaPipe detection.
Images where MediaPipe found no pose were dropped, leaving 15,790 of the 17,408 MPII
images that have keypoint annotations.

## Regenerating from raw MPII

The raw MPII Human Pose dataset (images + `mpii_human_pose_v1_u12_1.mat`) is distributed by
the MPII group for research purposes and is not redistributed here. See
<https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset>.
`src/pose_annotation/annotate.py` contains the MediaPipe annotation and person-matching
logic ported from the original `getdata.ipynb`.
