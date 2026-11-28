"""2D-only geometry. Reference-derived boxes/roll are TRAINING targets or marked oracles."""
import numpy as np
from PIL import Image

SIZE=256

def letterbox256(image):
    image=image.convert('RGB');w,h=image.size;scale=SIZE/max(w,h)
    offset=np.array([(SIZE-w*scale)/2,(SIZE-h*scale)/2])
    im=image.transform((SIZE,SIZE),Image.Transform.AFFINE,(1/scale,0,-offset[0]/scale,0,1/scale,-offset[1]/scale),Image.Resampling.BILINEAR,fillcolor=(114,114,114))
    return np.asarray(im).copy(),scale,offset

def rotation(degrees):
    angle=np.deg2rad(degrees);c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s],[s,c]])

def rotate_view(image,points,degrees,cover=None):
    r=rotation(degrees);inverse=r.T;size=image.shape[0]
    offset=np.array([size/2,size/2])-inverse@np.array([size/2,size/2])
    coeff=(*inverse[0],offset[0],*inverse[1],offset[1])
    result=Image.fromarray(image).transform((size,size),Image.Transform.AFFINE,coeff,Image.Resampling.BILINEAR,fillcolor=(114,114,114))
    p=(np.asarray(points)-.5)@r.T+.5
    mask=None
    if cover is not None:
        mask=np.asarray(Image.fromarray(cover.astype('uint8')*255).transform((size,size),Image.Transform.AFFINE,coeff,Image.Resampling.NEAREST,fillcolor=0))>0
    return np.asarray(result).copy(),p.astype('float32'),mask

def reference_roi(points):
    p=np.asarray(points);left=(p[...,33,:]+p[...,133,:])/2;right=(p[...,263,:]+p[...,362,:])/2
    angle=np.arctan2((right-left)[...,1],(right-left)[...,0])
    c,s=np.cos(angle),np.sin(angle);r=np.stack([np.stack([c,-s],-1),np.stack([s,c],-1)],-2)
    unrolled=(p-.5)@r+.5;center_unrolled=(unrolled.min(-2)+unrolled.max(-2))/2
    center=np.einsum('...i,...ji->...j',center_unrolled-.5,r)+.5
    side=np.clip(1.45*np.ptp(unrolled,axis=-2).max(-1),.10,1.8)
    return np.concatenate([center,side[...,None],angle[...,None]],-1).astype('float32')

def to_crop(points,roi):
    x,y,side,angle=roi;c,s=np.cos(angle),np.sin(angle);r=np.array([[c,-s],[s,c]])
    return ((np.asarray(points)-[x,y])@r/side+.5).astype('float32')

def from_crop(points,roi):
    x,y,side,angle=roi;c,s=np.cos(angle),np.sin(angle);r=np.array([[c,-s],[s,c]])
    return ((np.asarray(points)-.5)@r.T*side+[x,y]).astype('float32')

def shape_proxy(points):
    """Unverified 2D shape proxy for candidate review, NEVER a measured yaw angle."""
    p=np.asarray(points);l=(p[...,33,:]+p[...,133,:])/2;r=(p[...,263,:]+p[...,362,:])/2
    axis=r-l;d=np.linalg.norm(axis,axis=-1)
    return ((p[...,1,:]-(l+r)/2)*axis).sum(-1)/np.maximum(d*d,1e-8)
