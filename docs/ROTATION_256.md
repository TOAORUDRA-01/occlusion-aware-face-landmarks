# Rotation-aware 2D image detector

This experiment trains only the image stage. The existing coordinate-completion model and all previous checkpoints remain separate. Predictions are 478 projected 2D estimates in MediaPipe topology; they are not reconstructed anatomy, depth, clinical measurements, or verified identity features.

## What changed

The original photographs are uniformly letterboxed to 256 pixels without stretching. A small CNN trained from random initialization predicts a face center, square crop size and in-plane roll directly from pixels. A second CNN uses the resulting canonical crop, a train-only PCA shape decoder, multiscale image samples and two local refinement iterations to predict coordinates, positional uncertainty and synthetic visibility. No pretrained encoder or MediaPipe inference is needed after training.

Reference coordinates supervise crop targets during training. They are never an input to ordinary validation, test or deployment. The separately reported `oracle_reference_crop` diagnostic does use reference coordinates and is privileged; it is not deployable accuracy. An optional independently supplied detection box can identify a target face, but automatic-crop calibration does not establish coverage for that input mode. Multi-face selection without a hint is unvalidated.

Image pixels and reference coordinates rotate together during training (uniform -55 to +55 degrees). Structured occluders include contiguous regions, half faces and scattered dropout. This creates in-plane roll variation, not genuine changes in head yaw or pitch. Real turned faces are present in the photographs; visually reviewed turned/profile training examples receive three times the sampling weight.

## Data and annotation limits

The prepared private dataset contains 1,290 training, 150 validation and 150 test photographs. It adds 290 unused LaPa training photos and retains the previous validation/test cohorts. All images are reprocessed from original photographs rather than enlarged from the previous 128-pixel cache. The archive contains hashes, source identifiers, extraction audit, source notices and pose review records.

The private data-preparation script reproduces preparation from the existing private `dense478` source pool, `image_mesh` labels and MediaPipe task asset. It refuses to overwrite prepared targets; pass `--output` for a fresh directory. The number of accepted additional photos depends on the available source pool and teacher quality checks. Its pose contact sheets are annotation aids only; carry out a fresh visual review or retain the archived `pose_reviews.json` only when the record order is identical. Rebuilding data does not reproduce those manual annotations automatically.

Validation is split by the existing source grouping into 75 checkpoint-selection and 75 uncertainty-calibration photos. Photo/source hashes prevent exact cross-split reuse, but identities are not verified: this is not an identity-safe benchmark. The test cohort was used in earlier development, so results are exploratory rather than an untouched external validation.

Coarse pose reviews were made by assistant visual inspection: the 80 reviewed training photos include 19 frontal, 43 turned, 17 profile and one unclear; the 150 test photos include 91 frontal, 50 turned, one profile and eight unclear. These are appearance buckets, not measured yaw angles. The single profile test photo cannot establish profile performance. Display crops used for annotation do not enter model inference.

Targets are full-image MediaPipe 478-point pseudo-labels. Metrics measure agreement with that teacher, including potentially unreliable far-side or naturally occluded points. Synthetic visibility labels describe our pasted occluders and out-of-frame points; natural self-occlusion remains unlabelled. LaPa data retains its noncommercial research terms; the code license does not override dataset/image rights. Source notices are in `data/private/rotation256/source_notices`. This run uses previously obtained files and makes no fresh dataset-license verification claim.

## Reproduce in Colab

Open `Rotation_256_Colab.ipynb`. Upload `facial-structure-lab.zip`, the private `rotation256_inputs.zip`, and the previous `detector2d.pt` for comparison. The notebook installs dependencies, validates the code, runs a short software trial and then trains a fresh full run. CPU works; a Colab GPU should be faster. Training has 18 localizer epochs and 28 landmark epochs, with separate checkpoint selection. Existing output weights are never overwritten.

Local equivalents (from the project directory):

```powershell
python -m pytest tests/test_rotation_geometry.py tests/test_rotation_detector.py -q
python -m face_lab.train_rotation_detector --data data/private/rotation256 --old-model runs/uncertain2d_detector_20261128 --output runs/rotation256
python -m face_lab.rotation_detector --model runs/rotation256 --image photo.jpg --output prediction.npz
streamlit run rotation256_demo.py
```

The image CLI reads only pixels and weights. NPZ output contains 478 original-image pixel coordinates, per-point 2×2 covariance, marginal sigma, synthetic visibility probability and calibrated bounds. Large intervals indicate uncertainty, not guaranteed recovery of a person's hidden structure.

## Evaluation and next decision

The frozen detector is evaluated on 150 photos × 28 views: eight fixed clean/mask conditions at -35, 0 and +35 degrees, plus clean and half-face conditions at -60 and +60 degrees. Both the old detector and new detector see the same masked master images. The old detector receives a 128-pixel resize. Report inter-ocular-normalized error separately for visible and hidden points, by roll/mask and by reviewed pose. Eye separation becomes foreshortened in profile views, making this normalization less stable; profile errors should be inspected alongside overlays and label quality. A photo-cluster paired interval describes the hidden-error difference; repeated identities remain a limitation. NME is an error measure, not a recognition or percentage-accuracy score.

Temperature scaling uses selection photos. Split-conformal calibration uses 75 other photos, aggregating each photo's worst Mahalanobis error over all points and nine fixed selection views at 0/±30 degrees. Test coverage includes counts and Wilson intervals per condition, but is empirical: the test protocol changes angles to ±35/±60 and includes additional mask shapes. A nominal 90% guarantee cannot be transferred to those changed conditions. Natural occlusion, arbitrary partial images and supplied boxes also have no established guarantee. Conditional crop covariance does not explicitly model localizer uncertainty; calibrated bounds absorb total observed errors only under the calibration protocol and exchangeability assumptions.

Review the actual `runs/rotation256/metrics.json` and result report before adopting the checkpoint. Passing tests or finishing training does not prove improvement. Keep the previous model available. If the new image detector improves enough, generate fresh source-grouped out-of-fold predictions and retrain completion separately; the old completion weights are not compatible evidence for this new detector. More independent profile photos with trustworthy visibility/landmark annotation are needed before making profile claims.

This comparison changes data volume, input resolution, cropping, augmentation and architecture together. It evaluates the combined upgrade and does not isolate which change caused a gain. Separate ablations and a new external test cohort would be needed for that conclusion.
