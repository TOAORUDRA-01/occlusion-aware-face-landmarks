# Authorized prepared dataset format

The original private dataset and source-photo manifests are not public. Prepare authorized images and teaching labels yourself; original extraction/pool assets are not bundled. MediaPipe's 478-point Face Landmarker may provide pseudo-labels, which must be described as teacher estimates rather than manually verified anatomy.

The rotation trainer expects:

```
dataset/
  images/00000.jpg
  records.json
  targets.npz
  pose_reviews.json  # optional
```

`targets.npz` stores `points` as finite float32 `(N,478,2)` normalized to the uniformly letterboxed 256×256 frame. Preserve aspect ratio. `benchmark_template` is `(478,2)`, fitted only from training data. The published experiment froze its previous 1,000-training-photo mean for comparable masks; another dataset needs its own train-only template.

`records.json` is an ordered list matching the target/image order. Each record contains `image_id`, `split` (`train`, `validation`, `test`), `source_photo_id`, `image_sha256` (original source), `image_md5` (original source), `prepared_image` (relative path) and `prepared_sha256` (actual JPEG used for training). Include trusted identity/session identifiers where available; review `audit_splits` and `grouped_folds` for accepted fields. Never infer identity separation just from filenames. Do not derive mask placement from test-reference landmarks.

The trainer verifies prepared-image hashes and source-group split separation. Split the source photos/identities before generating variants. Validation is source-grouped into selection and calibration partitions. Use sufficiently many calibration groups for conformal rank correction; the recorded full run uses 75+75 validation photos.

Optional `pose_reviews.json` maps string record indices to objects with `pose_bucket` (`frontal`, `turned`, `profile`, `unclear`) and annotation provenance. Only training reviews affect sampling. Those appearance buckets are not measured yaw labels, and no pose metadata is an inference input.

The legacy completion trainer uses `image_inputs.npz` with `images` `(N,128,128,3)` uint8 and `points` `(N,478,2)`, plus matching `records.json`. See its loader and protocol documentation. Do not interchange the prepared 128- and 256-pixel formats.
