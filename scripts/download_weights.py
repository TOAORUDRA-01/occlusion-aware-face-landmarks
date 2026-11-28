"""Download published research checkpoints; no dataset or photo is downloaded."""
from pathlib import Path
import argparse
from huggingface_hub import hf_hub_download
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=Path('models/rotation256'))
p.add_argument('--include-legacy',action='store_true')
a=p.parse_args()
names=['rotation_detector.pt']
if a.include_legacy:names+=['detector2d.pt','completion2d.pt','pipeline2d.pt']
for name in names:print(hf_hub_download('TOAORUDRA1/occlusion-aware-face-landmarks',name,local_dir=a.output))
print('Research-only. The legacy completion is not compatible with the upgraded image detector.')
