# Implementation status

Implemented: RGB-only 478-point 2D detector; learned crop/roll estimation; 256px input; train-only shape decoder; multiscale local refinement; structured occluders; synthetic visibility and positional uncertainty; shared paired evaluation; separate legacy OOF detector/completion pipeline; source/hash split checks; Colab notebooks; local Streamlit demo; tests and model-release provenance.

Next: improve crop/roll estimation and out-of-distribution rejection; collect authorized, independent identity-separated evaluation data with real occlusions and enough profiles; generate new OOF predictions and retrain completion for the upgraded detector; evaluate calibration under matching and shifted conditions.

Exploratory later work: constrained 2D spatial warping and separately trained pixel inpainting. Neither is implemented or claimed in the released checkpoints. No 3D reconstruction is included.
