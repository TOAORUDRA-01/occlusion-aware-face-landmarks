"""Our 2D-only detector and soft-evidence completion network. Inputs at inference: RGB only."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .image_mesh import ImageMeshNet,letterbox,tensor_images,SIZE

SCHEMA='uncertain-image-completion-478-2d-v1'

def sample_patches(feature,points,radius=.06):
    offsets=torch.tensor([[-1,-1],[0,-1],[1,-1],[-1,0],[0,0],[1,0],[-1,1],[0,1],[1,1]],device=points.device,dtype=points.dtype)*radius
    grid=2*(points[:,:,None,:]+offsets)-1
    # B,C,478,9 -> B,478,9*C. All feature sampling depends on predictions, not labels.
    value=F.grid_sample(feature,grid,mode='bilinear',padding_mode='border',align_corners=False)
    return value.permute(0,2,3,1).flatten(2)

class ImageFeatures(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.GroupNorm(3,12),nn.GELU(),nn.Conv2d(12,16,3,2,1),nn.GroupNorm(4,16),nn.GELU())
    def forward(self,image,points):
        f=self.layers(image);local=sample_patches(f,points);glob=f.mean((2,3))[:,None].expand(-1,478,-1)
        return torch.cat([local,glob],-1)

class RefinedDetector(nn.Module):
    def __init__(self,mean,basis):
        super().__init__();self.coarse=ImageMeshNet(mean,basis);self.image_features=ImageFeatures()
        self.embedding=nn.Parameter(torch.randn(478,12)*.02)
        self.refiner=nn.Sequential(nn.Linear(160+12+2,64),nn.GELU(),nn.Linear(64,5))
        nn.init.zeros_(self.refiner[-1].weight);nn.init.zeros_(self.refiner[-1].bias)
    def forward(self,image):
        coarse,_=self.coarse(image);features=self.image_features(image,coarse)
        embed=self.embedding[None].expand(len(image),-1,-1);h=self.refiner(torch.cat([features,embed,coarse],-1))
        mean=coarse+.08*torch.tanh(h[...,:2])
        sigma=(.002+.04*F.softplus(h[...,2:4])).clamp(max=.5)
        return {'mean':mean,'sigma':sigma,'logits':h[...,4],'coarse':coarse}

def soft_mean_fit(template,points,visibility,sigma):
    """Differentiable weighted proper Procrustes. No visibility threshold or reference input."""
    w=(visibility/(sigma.square().mean(-1)+1e-6)).clamp(min=1e-6,max=1e5);w=w/w.sum(1,keepdim=True)
    a=template[None].expand(len(points),-1,-1);ac=(a*w[...,None]).sum(1,keepdim=True);bc=(points*w[...,None]).sum(1,keepdim=True)
    x=a-ac;y=points-bc;u,s,vh=torch.linalg.svd(x.transpose(1,2)@(w[...,None]*y))
    signs=torch.ones(len(points),2,device=points.device);signs[:,-1]=torch.linalg.det(u@vh)
    rotation=u@torch.diag_embed(signs)@vh
    scale=(s*signs).sum(1)/(w*x.square().sum(-1)).sum(1).clamp(min=1e-8)
    return x@(scale[:,None,None]*rotation)+bc

class SoftCompletion(nn.Module):
    """Trainable local image features + point tokens + visibility-weighted global context.

    This stage owns a common image encoder. It avoids assuming independently trained OOF
    detectors have interchangeable latent-feature channel meanings.
    """
    def __init__(self,template):
        super().__init__();self.register_buffer('template',torch.as_tensor(template,dtype=torch.float32).clone())
        self.image_features=ImageFeatures();self.embedding=nn.Parameter(torch.randn(478,12)*.02)
        self.token=nn.Sequential(nn.Linear(160+12+7,64),nn.GELU(),nn.Linear(64,48),nn.GELU())
        self.output=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,4))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
    def forward(self,image,points,visibility,sigma):
        baseline=soft_mean_fit(self.template,points,visibility,sigma)
        embed=self.embedding[None].expand(len(image),-1,-1)
        x=torch.cat([self.image_features(image,points),embed,points,visibility[...,None],torch.log(sigma.clamp(min=.002)),baseline],-1)
        tokens=self.token(x);weights=visibility/(sigma.square().mean(-1)+1e-6);weights=weights/weights.sum(1,keepdim=True).clamp(min=1e-8)
        context=(tokens*weights[...,None]).sum(1,keepdim=True).expand(-1,478,-1)
        h=self.output(torch.cat([tokens,context],-1));mean=baseline+.15*torch.tanh(h[...,:2])
        sd=(.002+.06*F.softplus(h[...,2:])).clamp(max=.5)
        return {'mean':mean,'sigma':sd,'baseline':baseline}

def gaussian_nll(mean,sigma,target,visible=None):
    value=(.5*((mean-target)/sigma).square()+torch.log(sigma)).sum(-1)
    if visible is None:return value.mean()
    weights=1+1.5*(1-visible.float());return (value*weights).sum()/weights.sum()

def detector_loss(output,target,visible):
    # Unweighted likelihood retains the intended per-point distribution; the coarse
    # geometric term stabilizes localization before local crops become useful.
    nll=gaussian_nll(output['mean'],output['sigma'],target)
    bce=F.binary_cross_entropy_with_logits(output['logits'],visible.float())
    coarse=F.smooth_l1_loss(output['coarse'],target)
    return nll+.2*bce+5*coarse

def correlated_noise(points,rng,scale=.012):
    """Smooth spatial field plus small independent residual; no reference coordinates."""
    p=np.asarray(points);centers=rng.uniform(.15,.85,(6,2));vectors=rng.normal(0,scale,(6,2))
    weights=np.exp(-((p[:,None,:]-centers)**2).sum(-1)/(.16**2))
    return p+weights@vectors+rng.normal(0,scale*.15,p.shape)

def oracle_inputs(visible_points,visible,template,fallback=None):
    """Reference-visible diagnostic only. Hidden reference values are never read."""
    from .protocol2d import weighted_similarity
    v=np.asarray(visible,bool);x=np.asarray(visible_points)
    if v.sum()<3:prior=np.asarray(fallback if fallback is not None else template)
    else:prior=weighted_similarity(template,x,v.astype(float))
    points=prior.astype('float32').copy();points[v]=x[v]
    sigma=np.full((478,2),.25,dtype='float32');sigma[v]=.005
    return points,v.astype('float32'),sigma

def load_pipeline(directory):
    c=torch.load(Path(directory)/'pipeline2d.pt',map_location='cpu',weights_only=True)
    if c['schema']!=SCHEMA:raise ValueError('Unsupported pipeline checkpoint')
    det=RefinedDetector(c['mean'],c['basis']);det.load_state_dict(c['detector'])
    comp=SoftCompletion(c['template']);comp.load_state_dict(c['completion'])
    return det.eval(),comp.eval(),c['calibration']

def predict_detector_photo(directory,image):
    """Standalone image stage. Sigma/probability scale comes from cross-fitted OOF data.

    No completion network is loaded; no conformal bound is claimed at this stage.
    """
    c=torch.load(Path(directory)/'detector2d.pt',map_location='cpu',weights_only=True)
    if c['schema']!=SCHEMA+'-detector':raise ValueError('Unsupported detector checkpoint')
    det=RefinedDetector(c['mean'],c['basis']);det.load_state_dict(c['state_dict']);det.eval();cal=c['calibration']
    rgb,scale,offset=letterbox(image)
    with torch.no_grad():d=det(tensor_images(rgb[None]))
    return {'mean':(d['mean'][0].numpy()*SIZE-offset)/scale,
            'sigma':d['sigma'][0].numpy()*cal['detector_sigma_scale']*SIZE/scale,
            'visibility_probability':torch.sigmoid(d['logits'][0]/cal['temperature']).numpy(),
            'uncertainty_scope':'OOF-scaled Gaussian sigma and synthetic visibility only; no conformal bounds before final calibration.'}

def predict_photo(directory,image):
    det,comp,cal=load_pipeline(directory);rgb,scale,offset=letterbox(image)
    with torch.no_grad():
        x=tensor_images(rgb[None]);d=det(x);v=torch.sigmoid(d['logits']/cal['temperature']);sd=d['sigma']*cal['detector_sigma_scale']
        c=comp(x,d['mean'],v,sd)
    mean=(c['mean'][0].numpy()*SIZE-offset)/scale;sd=c['sigma'][0].numpy()*SIZE/scale
    q=cal['completion_conformal_q90'];radius=q*sd
    return {'mean':mean,'sigma':sd,'visibility_probability':v[0].numpy(),'lower90':mean-radius,'upper90':mean+radius,
            'covariance_diagonal':sd**2,'calibration_scope':cal['scope']}
