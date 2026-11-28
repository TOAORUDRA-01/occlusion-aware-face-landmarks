# Third-party data and software

LaPa dataset: Yinglu Liu, Hailin Shi, Hao Shen, Yue Si, Xiaobo Wang and Tao Mei, “A New Dataset and Boundary-Attention Semantic Segmentation for Face Parsing,” AAAI 2020, pp. 11637–11644. Official source: https://github.com/jd-opensource/lapa-dataset . The dataset README specifies noncommercial research/teaching/publication/personal experimentation. The source repository's Apache-2.0 notice does not override those dataset terms. Original photos were previously obtained through the documented project mirror; they are not redistributed in this release.

MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker . Used to obtain 478-point full-image pseudo-labels. Its pretrained model assets are not bundled. This project did not train the MediaPipe teacher and does not treat its labels as independent anatomy.

PyTorch, NumPy, Pillow, scikit-learn, threadpoolctl, Streamlit, Matplotlib, pytest and huggingface_hub remain under their respective licenses. They are installed separately, not relicensed by this repository.

Public assets contain aggregate numeric charts only. Dataset photographs, per-person landmarks, notebook outputs, credentials and private source manifests are excluded. Trained weights are distributed separately under the model release notice; they are not covered by the code's MIT license.
