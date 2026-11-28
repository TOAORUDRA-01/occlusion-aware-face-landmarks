"""RGB-only inference. No MediaPipe, reference landmarks or occlusion mask is loaded."""
import argparse
import numpy as np
from PIL import Image,ImageOps
from .uncertain2d import predict_photo,predict_detector_photo

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--image',required=True);p.add_argument('--output',required=True);p.add_argument('--detector-only',action='store_true');a=p.parse_args()
    with Image.open(a.image) as im:photo=ImageOps.exif_transpose(im).convert('RGB')
    result=(predict_detector_photo if a.detector_only else predict_photo)(a.model,photo);np.savez_compressed(a.output,**result)
    print('Saved 478 predicted 2D positions, uncertainty and visibility probabilities'+('. No completion network was loaded.' if a.detector_only else ', with calibrated bounds.'))

if __name__=='__main__':main()
