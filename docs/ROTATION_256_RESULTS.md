# Rotation-aware image detector: Colab results

Image stage only; previous completion weights preserved. Scores measure MediaPipe pseudo-label agreement on the reused development cohort.

| Detector | All NME | Visible NME | Hidden NME |
|---|---:|---:|---:|
| old_detector | 56.373% | 56.976% | 52.680% |
| rotation_detector | 29.082% | 28.652% | 28.914% |
| oracle_reference_crop | 13.419% | 13.220% | 14.087% |

Paired hidden-error improvement (old minus new): 23.766 percentage points; exploratory 95% interval [22.031, 25.504].

The reference-crop oracle uses privileged target coordinates. It is not deployed performance.

1,290 train / 75 selection / 75 calibration / 150 test photos; 4,200 fixed test views. Test pose reviews: 91 frontal, 50 turned, one profile, eight unclear. A single profile photo cannot validate profile performance. No independent identity split or real-occlusion landmark validation is established.

Six tests and fresh-process pixel-only inference passed. Source, protocol, calibration, per-case errors and environment are included. Do not feed this detector into old completion weights without new OOF predictions and separate retraining.

## Hidden error by image-plane rotation

| Roll | Previous | New |
|---:|---:|---:|
| -60° | 77.898% | 51.222% |
| -35° | 59.324% | 27.130% |
| 0° | 30.718% | 22.978% |
| 35° | 57.322% | 25.987% |
| 60° | 102.186% | 81.135% |

±60° has clean and half-face conditions only; -35/0/+35° each have eight conditions. These are rolls, not head-yaw bins.

Calibration uses nine views at 0/±30°. Coverage on the changed ±35°/±60° mask protocol is empirical, with no transferred nominal 90% guarantee.

See `metrics.json` for coarse reviewed-pose errors and coverage with counts/intervals; source images and identity annotations do not establish anatomical ground truth. The profile diagnostic displays the sole reviewed profile test photo and cannot validate profile generalization.