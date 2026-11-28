# Separate image detection and 2D completion — 478 points

This version keeps the two networks and their training separate. No z coordinate, 3D prior, 3D data collection, face recognition or clinical inference is included. The existing image CNN and old exactly-150-hidden coordinate checkpoint are preserved.

## Training stages

1. Run the shared evaluation tests and aligned mean-face baseline first. Every method uses the same reference eye-center distance, test photos and occluders. “Error” means agreement with full-image MediaPipe pseudo-labels, not independent anatomical error.
2. Train independent image detectors in five source-group folds. Each detector's CNN starts randomly and its PCA decoder uses only its fold-training labels. The previous CNN trained on all 1,000 images is never reused for out-of-fold predictions. When verified identity/session IDs are supplied, connected groups preserve them alongside photo IDs and hashes. Current identities are unknown; folds are source-photo proxies, not verified identity-disjoint folds.
3. Save out-of-fold coordinates, per-axis sigma, synthetic visibility logits, photo indexes and packed pixel-occluder masks. Cross-fit scalar visibility temperatures and sigma scales over the OOF folds. These fits do not prove calibration on a different detector or data distribution; report measured coverage/Brier scores.
4. Train the final image detector on the complete training split, selecting its checkpoint on 75 validation photos. It includes our coarse CNN plus predicted-coordinate local feature sampling/refinement, a synthetic visibility head and diagonal Gaussian positional uncertainty, trained with Gaussian NLL, synthetic-visibility BCE and a coarse-coordinate term.
5. **Stop and save the image stage.** Its artifacts are `detector2d.pt`, `oof_predictions.npz`, `oof_audit.json` and `protocol_before_training.json`. No completion training has happened at this stop.
6. Resume separately to train `SoftCompletion` from the saved OOF predictions. Inputs are positions, visibility probabilities, per-axis uncertainty and image features. A common completion-owned image encoder avoids mixing incompatible feature-channel meanings from separately initialized fold detectors. Shared point tokens and visibility/precision-weighted global context replace any visibility threshold. A soft weighted Procrustes mean gives the initial layout. The detector remains frozen and is excluded from the completion optimizer. Spatially correlated noise and variable structured point dropout augment OOF predictions.
7. Select completion using the same 75 selection photos; reserve the other 75 validation photos for split-conformal interval fitting only. Freeze and reload the final checkpoint before test evaluation. Joint fine-tuning is deliberately absent in this version.

The CLI exposes both stages:

```powershell
python -m face_lab.benchmark_mean2d --data data/private/image_mesh --output runs/mean_baseline2d
python -m face_lab.train_pipeline2d --data data/private/image_mesh --output runs/detector_stage --detector-only
python -m face_lab.train_pipeline2d --data data/private/image_mesh --output runs/completion_stage --resume-detector runs/detector_stage
```

To run only the saved image detector: `python -m face_lab.infer_pipeline2d --detector-only --model runs/detector_stage --image photo.jpg --output detector_prediction.npz`. This loads no completion network. Its sigma/visibility scaling comes from OOF predictions; it does not claim conformal bounds before the final calibration step.

The resume step verifies the original training-data hashes and training IDs. It reconstructs the exact masked OOF photographs from packed masks and original resized images; it does not rerun detector training. Keep the detector-stage directory, especially the OOF cache, before a Colab runtime expires. Use a new output directory for each experiment. `--smoke` runs a reduced 96/15/15/30-photo software check with very short training; its results are not an accuracy study. Full defaults are five OOF detectors × 12 epochs, a final detector × 24 epochs, then completion × 24 epochs.

## Occlusion protocol

Completion point dropout selects exactly 24–334 of 478 indices (5–70%) using a training template: anatomical neighborhoods for eyes/brows/nose/mouth/jaw, one side, contiguous blobs and some scatter. Pixel occluders for detector training are rectangles, ellipses, half-planes and scattered patches. Their nominal 5–70% template coverage does not guarantee the same fraction on an actual photograph; per-case actual visible/hidden counts are saved. An occluder's location/extent never uses the test photograph's reference landmarks. References determine synthetic visibility labels and scoring membership only.

Diagonal bands and double blobs are withheld from training and checkpoint selection. The seven fixed evaluation conditions are defined centrally in `protocol2d.py`. Added-occluder visibility labels do not establish natural visibility or self-occlusion. No pose buckets are inferred from unverified heuristics.

## Shared comparisons and uncertainty

Compare detector alone, detector plus completion, completion with reference-visible points (the oracle-input diagnostic), and a mean face aligned using reference-visible points. The last two receive privileged reference-visible information and are not deployable image-only systems. Also report a deployable mean baseline aligned with soft detector evidence. If fewer than three reference-visible points remain, the privileged methods use the fixed training mean in the image frame; the fallback flag is saved. Oracle completion is not a guaranteed mathematical upper bound.

Every case reports visible, hidden and all-point NME, with counts. The reference eye distance is midpoint(33,133) to midpoint(263,362). Macro per-photo results and photo-cluster bootstrap 95% intervals avoid counting repeated masks as independent photos. Unknown repeated identities can still invalidate stronger independence claims.

Each network predicts a mean plus diagonal Gaussian sigma; Gaussian NLL alone does not guarantee calibrated uncertainty. Conformal calibration uses one maximum standardized score per calibration photo, over all 478 positions and the five training-family mask conditions. Finite-sample rank correction is applied; insufficient calibration groups cause an error rather than a fabricated bound. At a nominal 90% level this targets a conservative photo-level simultaneous ellipse. The exported x/y bounds enclose that ellipse. Coverage counts and Wilson 95% intervals are reported per condition, alongside pointwise coverage and synthetic visibility Brier score. Held-out mask geometries and natural occlusions are distribution-shift diagnostics, without a nominal-coverage guarantee. Calibration to pseudo-labels says nothing about uncertainty in true anatomy.

## Image-only inference

```powershell
python -m face_lab.infer_pipeline2d --model runs/completion_stage --image permitted_photo.jpg --output predicted_mesh.npz
```

Only the photograph and saved weights/calibration enter this route. It returns original oriented-image pixel positions, sigma, covariance diagonal, synthetic-visibility probabilities and calibrated bounds. There is no reference-landmark, true visibility-mask or MediaPipe input. It expects one main face, always outputs a layout, and has no reliable face-presence or target-selection rejection. Large rotations, arbitrary partial crops and real masks remain difficult/unvalidated.

## Real occlusions: explicit pending evidence

The current prepared set has no independently verified natural visibility labels. A real-occlusion score must not be manufactured from synthetic rectangles. `evaluate_real2d.py` accepts an external JSON list; each entry contains:

```json
{
  "image_id": "external_photo_001",
  "image": "images/001.png",
  "annotations": "labels/001.npz",
  "image_sha256": "actual image-file SHA-256",
  "source_photo_id": "independently verified source group",
  "identity_id": "verified identifier if available",
  "visibility_verified": true,
  "coordinate_space": "oriented_image_pixels",
  "occlusion_type": "real_hand",
  "reference_provenance": "describe how the 478 reference positions were annotated",
  "pose_verified": false
}
```

The NPZ must contain finite `points` (478×2) and manually reviewed `visible` (478). Do not substitute LaPa's 106 manual landmarks for a 478-point reference. Partial/cropped or natural-hidden labels remain estimates with explicit provenance. Add a `pose_bucket` only alongside verified `pose_verified: true`. Paths resolve relative to the manifest. Image hashes and available identity/session/photo/hash groups are checked against the exact original training manifest before scoring. Do not invent identity IDs. Preserve dataset permissions and privacy; the source archive excludes data and weights.

```powershell
python -m face_lab.evaluate_real2d --model runs/completion_stage --manifest real_test/manifest.json --training-records data/private/image_mesh/records.json --output runs/real_occlusion2d
```

## Run status

Implementation and test results are recorded separately from trained-model results. A passing software smoke run is not evidence of improved reconstruction. Read the generated `metrics.json` before claiming either improvement over the aligned mean or calibrated coverage. The previous image model's 29.01% and coordinate model's 2.947% scores belong to different protocols and must not be relabeled as results for this pipeline.
