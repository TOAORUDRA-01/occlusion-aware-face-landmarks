# Occlusion-Aware 2D Facial Landmark Estimation

[Model weights](https://huggingface.co/TOAORUDRA1/occlusion-aware-face-landmarks) · [Training protocol](docs/ROTATION_256.md) · [Measured results](docs/ROTATION_256_RESULTS.md)

A PyTorch research project that estimates **478 projected 2D facial landmarks from RGB pixels**, including plausible positions in synthetically covered regions. It combines a learned face/roll localizer, 256-pixel canonical crops, a train-only PCA shape decoder, multiscale image features, iterative local refinement and per-point uncertainty. The CNNs are randomly initialized; MediaPipe supplies the teaching labels. MediaPipe is not called during image-only inference.

The separate legacy image-to-completion pipeline is included for comparison. **It has not been retrained for the upgraded detector; do not connect those checkpoints directly.** This project estimates coordinates and does not generate missing photograph pixels or 3D anatomy.

## Results

1,290 training / 75 checkpoint-selection / 75 calibration / 150 test photographs. The final development benchmark contains 4,200 clean/masked/rotated views from those 150 test photos. Lower NME is better; normalization is by reference eye-center separation.

| Image detector | All-point NME | Visible NME | Hidden NME |
|---|---:|---:|---:|
| Previous detector, reevaluated on the same views | 56.373% | 56.976% | 52.680% |
| Rotation-aware detector | **29.082%** | **28.652%** | **28.914%** |

Paired hidden-error reduction: **23.766 percentage points** (about 45.1% relative), exploratory photo-cluster 95% interval [22.031, 25.504]. These numbers measure agreement with MediaPipe pseudo-labels on a **reused development cohort**, not independent anatomical accuracy. The experiment changes data volume and architecture together; it does not isolate individual contributions.

![Hidden landmark error by image-plane rotation](assets/error_by_roll.png)

±60° uses two mask conditions; -35/0/+35° each use eight. Extreme rolls remain difficult. The sole reviewed profile test photo cannot establish profile generalization. Checkpoint selection never reads final test errors, but earlier project development used this cohort. Unknown identities mean source/hash grouping is not a verified identity-disjoint split.

## Quick start

Python 3.11 or 3.12. CPU inference works; a GPU is optional. The latest image checkpoint is 3.13 MB on disk. Runtime memory is larger and has not been profiled on a 4 GB GPU.

```bash
git clone https://github.com/TOAORUDRA-01/occlusion-aware-face-landmarks.git
cd occlusion-aware-face-landmarks
python -m pip install -e ".[test,demo]"
python scripts/download_weights.py
python -m face_lab.rotation_detector --model models/rotation256 --image your_photo.jpg --output prediction.npz
streamlit run app.py
```

Only pixels and saved weights enter ordinary inference. The NPZ contains original-image 2D means, 2×2 covariance, sigma, synthetic visibility probabilities and bounds. Use only photographs you have permission to process. The local demo processes uploads locally; downloading model weights contacts Hugging Face.

## Training and evaluation

`Rotation_256_Colab.ipynb` trains the image stage separately. Upload a prepared, authorized private dataset and the legacy baseline checkpoint. The detector has 18 localizer epochs and 28 landmark epochs. Training rotations span ±55°; test rolls include ±35° and held-out ±60°. Source-photo grouping and exact-hash audits are implemented, with stronger identity/session grouping only when trustworthy metadata is available.

```bash
python -m pytest -q
python -m face_lab.train_rotation_detector --data data/private/rotation256 --old-model models/rotation256 --output runs/new_rotation
```

The training comparison needs `python scripts/download_weights.py --include-legacy`. See [prepared data format](docs/DATA_FORMAT.md). Private source photos, labels, manifests and original preparation assets are deliberately excluded, so the original benchmark cannot be independently recreated from this repository alone. No dataset is silently downloaded.

`Separate_2D_Pipeline_Colab.ipynb` and `face_lab.train_pipeline2d` implement separate OOF image-detector and soft-evidence completion training. Keep their data format and checkpoints distinct from the 256-pixel experiment. The archived notebook's `facial-structure-lab.zip` means a source ZIP exported from this repository; no datasets or weights belong inside that ZIP.

Six rotation-specific tests and fresh-process RGB-only inference passed in the recorded Colab run. Their records are under `results/`. Additional protocol, legacy network and transform tests are included. CI runs the published suite on CPU; see the Actions tab for its current status.

## Scope and limitations

- Research prototype: no clinical assessment, face-shape diagnosis or identity recognition.
- Hidden positions are plausible estimates, not recovered hidden anatomy. Pixel inpainting, nonlinear spatial warping and 3D reconstruction remain planned.
- The detector expects one main face and can produce a layout even when a face is absent; reliable face-presence rejection, arbitrary partial crops and multi-face target selection are not established.
- Synthetic visibility is not natural/self-occlusion visibility. Large pose changes, blur, small faces and real occluders require further validation.
- Covariance is conditional on the predicted crop. Calibration uses 0/±30° views; coverage on the changed ±35°/±60° test protocol is empirical, with no transferred 90% guarantee.
- No independent identity-separated or demographic performance audit has been completed. Do not use this prototype to make decisions about people.

## Data, licenses and provenance

Code is MIT licensed. Trained checkpoints are a separate **noncommercial research release**; see the [model card](https://huggingface.co/TOAORUDRA1/occlusion-aware-face-landmarks) and `LICENSE-model.txt` there. A code license does not change training-data rights.

The experiment uses previously obtained [LaPa](https://github.com/jd-opensource/lapa-dataset) photographs, with full-image MediaPipe 478-point pseudo-labels. LaPa's official README restricts the dataset to noncommercial research, teaching, scientific publication and personal experimentation. Its repository's Apache-2.0 code notice is not blanket commercial permission for dataset photographs. No LaPa photographs, private landmark arrays or per-person results are redistributed here.

See [third-party notices](THIRD_PARTY_NOTICES.md), [model card](MODEL_CARD.md), [implementation plan](docs/IMPLEMENTATION_PLAN.md) and `results/metrics.json` for provenance and practical limits.
