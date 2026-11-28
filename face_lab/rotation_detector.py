"""Our RGB-only 256-pixel detector: learned localization/unrolling and multiscale refinement."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .rotation_geometry import letterbox256,SIZE

SCHEMA='own-localizer-multiscale256-478-2d-v1'

def images_tensor(images):return torch.as_tensor(np.asarray(images).transpose(0,3,1,2).copy(),dtype=torch.float32)/127.5-1

def block(a,b,k=3):return nn.Sequential(nn.Conv2d(a,b,k,2,k//2),nn.GroupNorm(4,b),nn.GELU())

class FaceLocalizer(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(block(3,16,5),block(16,24),block(24,32),block(32,48))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(48*4*4,128),nn.GELU(),nn.Linear(128,4))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,image):
        small=F.interpolate(image,size=(128,128),mode='bilinear',align_corners=False)
        h=self.head(F.adaptive_avg_pool2d(self.encoder(small),(4,4)))
        return torch.cat([torch.sigmoid(h[:,:2]),.08+1.72*torch.sigmoid(h[:,2:3]),np.pi*torch.tanh(h[:,3:4])],-1)

def rotation_matrix(angle):
    c,s=torch.cos(angle),torch.sin(angle)
    return torch.stack([torch.stack([c,-s],-1),torch.stack([s,c],-1)],-2)

def crop_images(images,roi):
    theta=torch.cat([roi[:,2,None,None]*rotation_matrix(roi[:,3]),2*roi[:,:2,None]-1],-1)
    grid=F.affine_grid(theta,(len(images),3,SIZE,SIZE),align_corners=False)
    # Neutral padding, not data-dependent hidden reference content.
    return F.grid_sample(images+.106,grid,align_corners=False,padding_mode='zeros')-.106

def points_to_crop(points,roi):return ((points-roi[:,None,:2])@rotation_matrix(roi[:,3]))/roi[:,None,2:3]+.5

def points_from_crop(points,roi):return (points-.5)@rotation_matrix(roi[:,3]).transpose(1,2)*roi[:,None,2:3]+roi[:,None,:2]

def covariance_to_frame(sigma,roi):
    r=rotation_matrix(roi[:,3])[:,None]
    return roi[:,None,2,None,None].square()*(r@torch.diag_embed(sigma.square())@r.transpose(-1,-2))

def local_features(feature,points,radius):
    offsets=torch.tensor([[0,0],[-1,0],[1,0],[0,-1],[0,1]],device=points.device,dtype=points.dtype)*radius
    v=F.grid_sample(feature,2*(points[:,:,None]+offsets)-1,align_corners=False,padding_mode='border')
    return v.permute(0,2,3,1).flatten(2)

class CropLandmarker(nn.Module):
    def __init__(self,mean,basis):
        super().__init__();self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32).reshape(956).clone());self.register_buffer('basis',torch.as_tensor(basis,dtype=torch.float32).clone())
        self.encoder=nn.ModuleList([block(3,16),block(16,24),block(24,48),block(48,64),block(64,96)])
        self.global_head=nn.Sequential(nn.Flatten(),nn.Linear(96*4*4,256),nn.GELU(),nn.Linear(256,len(basis)))
        nn.init.zeros_(self.global_head[-1].weight);nn.init.zeros_(self.global_head[-1].bias)
        self.context=nn.Linear(96,16);self.embedding=nn.Parameter(torch.randn(478,8)*.02)
        self.refine=nn.Sequential(nn.Linear(200+16+8+2,64),nn.GELU(),nn.Linear(64,5))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
    def forward(self,image):
        pyramid=[];x=image
        for layer in self.encoder:x=layer(x);pyramid.append(x)
        coefficients=6*torch.tanh(self.global_head(F.adaptive_avg_pool2d(x,(4,4)))/6)
        coarse=(self.mean+coefficients@self.basis).reshape(-1,478,2);points=coarse
        context=self.context(x.mean((2,3)))[:,None].expand(-1,478,-1);embedding=self.embedding[None].expand(len(x),-1,-1)
        for radius in [.06,.025]:
            f=torch.cat([local_features(pyramid[0],points,radius),local_features(pyramid[1],points,radius),context,embedding,points],-1)
            h=self.refine(f);points=points+.06*torch.tanh(h[...,:2])
        return {'mean':points,'sigma':(.002+.04*F.softplus(h[...,2:4])).clamp(max=.5),'logits':h[...,4],'coarse':coarse}

def forward_detector(localizer,landmarker,image,roi=None):
    if roi is None:roi=localizer(image)
    output=landmarker(crop_images(image,roi));mean=points_from_crop(output['mean'],roi);cov=covariance_to_frame(output['sigma'],roi)
    return {'mean':mean,'covariance':cov,'sigma':torch.diagonal(cov,dim1=-2,dim2=-1).sqrt(),'logits':output['logits'],'roi':roi,'crop':output}

def load_detector(folder):
    c=torch.load(Path(folder)/'rotation_detector.pt',map_location='cpu',weights_only=True)
    if c['schema']!=SCHEMA:raise ValueError('Wrong rotation-detector schema')
    loc=FaceLocalizer();loc.load_state_dict(c['localizer']);lm=CropLandmarker(c['mean'],c['basis']);lm.load_state_dict(c['landmarker'])
    return loc.eval(),lm.eval(),c['calibration']

def predict_image(folder,image,box=None,roll_degrees=0.):
    """Only photo + weights, or an explicitly supplied pixel box. No reference coordinates."""
    loc,lm,cal=load_detector(folder);rgb,scale,offset=letterbox256(image);roi=None
    if box is not None:
        left,top,right,bottom=np.asarray(box,float)
        if right<=left or bottom<=top:raise ValueError('Box must have positive width and height')
        center=(np.array([(left+right)/2,(top+bottom)/2])*scale+offset)/SIZE
        roi=torch.tensor([[*center,1.45*max(right-left,bottom-top)*scale/SIZE,np.deg2rad(roll_degrees)]],dtype=torch.float32)
    with torch.no_grad():out=forward_detector(loc,lm,images_tensor(rgb[None]),roi)
    mean=(out['mean'][0].numpy()*SIZE-offset)/scale;cov=out['covariance'][0].numpy()*(SIZE/scale)**2
    sigma=np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1));q=cal['q90'];radius=q*sigma
    return {'mean':mean,'sigma':sigma,'covariance':cov,'lower90':mean-radius,'upper90':mean+radius,
            'visibility_probability':torch.sigmoid(out['logits'][0]/cal['temperature']).numpy(),
            'box_source':'supplied independent hint' if box is not None else 'our learned pixel localizer',
            'calibration_scope':cal['scope'] if box is None else 'Supplied-box conditional input; automatic-crop calibration coverage is not established.'}

if __name__=='__main__':
    import argparse
    from PIL import Image,ImageOps
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--image',required=True);p.add_argument('--output',required=True);p.add_argument('--box',type=float,nargs=4);a=p.parse_args()
    with Image.open(a.image) as im:photo=ImageOps.exif_transpose(im).convert('RGB')
    np.savez_compressed(a.output,**predict_image(a.model,photo,a.box));print('Saved image-only 478-point 2D estimates, covariance and bounds.')
