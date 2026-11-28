"""Custom image-to-478-landmark CNN. No MediaPipe calls or landmark inputs at inference."""
from pathlib import Path
from io import BytesIO
import copy,json,hashlib,random
import numpy as np
from PIL import Image,ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

SIZE=128
SCHEMA='rgb128-cnn-pca64-mesh478-v1'
CASES=('clean','left','right','band','lower')

def letterbox(image,size=SIZE):
    image=image.convert('RGB');w,h=image.size
    if min(w,h)<2:raise ValueError('Image dimensions must be at least 2 pixels')
    scale=size/max(w,h);offset=np.array([(size-w*scale)/2,(size-h*scale)/2])
    coeff=(1/scale,0,-offset[0]/scale,0,1/scale,-offset[1]/scale)
    result=image.transform((size,size),Image.Transform.AFFINE,coeff,Image.Resampling.BILINEAR,fillcolor=(114,114,114))
    return np.asarray(result).copy(),scale,offset

def occlude(image,case,rng=None):
    a=np.asarray(image).copy();h,w=a.shape[:2];cover=np.zeros((h,w),dtype=bool)
    rects={'left':(0,0,.5,1),'right':(.5,0,1,1),'band':(0,.3,1,.5),'lower':(.2,.55,.8,.85)}
    if case=='random':
        if rng is None:raise ValueError('Random mask needs a seeded generator')
        rw,rh=rng.uniform(.15,.45,2);x,y=rng.uniform(0,1-rw),rng.uniform(0,1-rh);rect=(x,y,x+rw,y+rh)
    elif case=='clean':return a,cover
    elif case in rects:rect=rects[case]
    else:raise ValueError('Unknown pixel mask')
    x0,y0,x1,y1=np.rint(np.asarray(rect)*[w,h,w,h]).astype(int)
    cover[y0:y1,x0:x1]=True;a[cover]=[45,50,57];return a,cover

def covered_points(points,cover):
    xy=np.asarray(points);h,w=cover.shape
    in_frame=(xy[:,0]>=0)&(xy[:,0]<1)&(xy[:,1]>=0)&(xy[:,1]<1)
    indexes=np.floor(xy*[w,h]).astype(int);indexes[:,0]=indexes[:,0].clip(0,w-1);indexes[:,1]=indexes[:,1].clip(0,h-1)
    return cover[indexes[:,1],indexes[:,0]] & in_frame

def tensor_images(images):
    return torch.from_numpy(np.asarray(images).transpose(0,3,1,2).copy()).float()/127.5-1.

def eye_distance(p):return np.linalg.norm((p[...,33,:]+p[...,133,:])/2-(p[...,263,:]+p[...,362,:])/2,axis=-1)

class ImageMeshNet(nn.Module):
    def __init__(self,mean,basis):
        super().__init__();self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32).reshape(956).clone());self.register_buffer('basis',torch.as_tensor(basis,dtype=torch.float32).clone())
        layers=[];old=3
        for channels in [16,24,48,64,96]:
            layers.extend([nn.Conv2d(old,channels,3,stride=2,padding=1),nn.GroupNorm(4,channels),nn.GELU()]);old=channels
        self.encoder=nn.Sequential(*layers)
        self.features=nn.Sequential(nn.Flatten(),nn.Linear(96*4*4,256),nn.GELU(),nn.Dropout(.1))
        self.head=nn.Linear(256,basis.shape[0]);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,rgb):
        coeff=6*torch.tanh(self.head(self.features(self.encoder(rgb)))/6)
        points=(self.mean+coeff@self.basis).reshape(-1,478,2)
        return points,coeff

class TrainingImages(Dataset):
    def __init__(self,images,points,mean,basis):
        self.images=images;self.points=points;self.epoch=0;self.mean=mean;self.basis=basis
        self.coefficients=(points.reshape(len(points),-1)-mean)@np.linalg.pinv(basis)
    def __len__(self):return len(self.images)
    def __getitem__(self,i):
        rng=np.random.default_rng(47800+self.epoch*100003+i)
        image=Image.fromarray(self.images[i]);image=ImageEnhance.Brightness(image).enhance(float(rng.uniform(.8,1.2)));image=ImageEnhance.Contrast(image).enhance(float(rng.uniform(.85,1.15)))
        case='clean' if self.epoch<5 or rng.random()<.25 else rng.choice(['left','right','band','lower','random'])
        image,cover=occlude(np.asarray(image),case,rng)
        hidden=covered_points(self.points[i],cover)
        return tensor_images(image[None])[0],torch.from_numpy(self.points[i]),torch.from_numpy(self.coefficients[i].astype('float32')),torch.from_numpy(hidden),torch.tensor(eye_distance(self.points[i]),dtype=torch.float32)

def evaluate(model,images,points):
    model.eval();predictions=[];rows=[];visibility=[]
    with torch.no_grad():
        for case in CASES:
            masked=[];hidden=[]
            for image,p in zip(images,points):
                x,c=occlude(image,case);masked.append(x);hidden.append(covered_points(p,c))
            pred=[]
            for start in range(0,len(masked),32):pred.append(model(tensor_images(masked[start:start+32]))[0].numpy())
            pred=np.concatenate(pred);hidden=np.asarray(hidden);d=np.linalg.norm(pred-points,axis=-1);iod=eye_distance(points)
            if not np.isfinite(pred).all():raise ValueError('Non-finite image predictions')
            for i in range(len(points)):
                rows.append({'image_index':i,'case':case,'all_nme':float(d[i].mean()/iod[i]),'hidden_count':int(hidden[i].sum()),'hidden_nme':float(d[i,hidden[i]].mean()/iod[i]) if hidden[i].any() else None})
            predictions.append(pred);visibility.append(hidden)
    score=float(np.mean([r['all_nme'] for r in rows]));return score,rows,np.asarray(predictions),np.asarray(visibility)

def load_image_model(directory):
    c=torch.load(Path(directory)/'image_model.pt',map_location='cpu',weights_only=True)
    if c['schema']!=SCHEMA:raise ValueError('Not this image-model schema')
    model=ImageMeshNet(c['mean'],c['basis']);model.load_state_dict(c['state_dict']);return model.eval()

def predict_image(model,image):
    """Only model weights and RGB image are inputs. Output coordinates are in original pixels."""
    rgb,scale,offset=letterbox(image)
    with torch.no_grad():q=model(tensor_images(rgb[None]))[0].numpy()[0]
    q=(q*SIZE-offset)/scale
    if not np.isfinite(q).all():raise ValueError('Non-finite predicted mesh')
    return q

def train_image_model(data_dir,output,epochs=80):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2);torch.manual_seed(421478);np.random.seed(421478);random.seed(421478)
    root=Path(data_dir);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    payload=np.load(root/'image_inputs.npz',allow_pickle=False);images=payload['images'];points=payload['points'];records=json.loads((root/'records.json').read_text())
    if images.shape!=(1300,SIZE,SIZE,3) or images.dtype!=np.uint8 or points.shape!=(1300,478,2):raise ValueError('Unexpected image training arrays')
    splits={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','validation','test']}
    assert {s:len(v) for s,v in splits.items()}=={'train':1000,'validation':150,'test':150}
    for field in ['source_photo_id','image_md5']:
        assert len(set(r[field] for r in records))==len(records)
    tr=splits['train'];va=splits['validation'];te=splits['test']
    with threadpool_limits(limits=1):
        pca=PCA(n_components=64,svd_solver='full').fit(points[tr].reshape(len(tr),-1))
        mean=pca.mean_.astype('float32');basis=(pca.components_*np.sqrt(pca.explained_variance_)[:,None]).astype('float32')
    dataset=TrainingImages(images[tr],points[tr],mean,basis)
    loader=DataLoader(dataset,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(421478))
    model=ImageMeshNet(mean,basis);initial=evaluate(model,images[va],points[va])[0];best=initial;state=copy.deepcopy(model.state_dict());best_epoch=0;history=[];stale=0
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.005);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=3e-6)
    print('OWN IMAGE CNN: random initialization, RGB-only input, no pretrained image encoder',flush=True)
    print('Mean-template validation NME',round(100*initial,3),'percent; PCA variance fraction',float(pca.explained_variance_ratio_.sum()),flush=True)
    for epoch in range(1,epochs+1):
        dataset.epoch=epoch-1;model.train();losses=[]
        for x,y,coeff,hidden,iod in loader:
            pred,c=model(x);dist=torch.sqrt(((pred-y)**2).sum(-1)+1e-10);weights=1+hidden.float()*1.5
            coordinate=((dist*weights).sum(1)/weights.sum(1)/iod).mean()
            loss=coordinate+.05*nn.functional.smooth_l1_loss(c,coeff)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();losses.append(loss.item())
        scheduler.step();score,_,_,_=evaluate(model,images[va],points[va]);history.append({'epoch':epoch,'loss':float(np.mean(losses)),'validation_all_nme':score})
        if score<best-1e-6:best=score;state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if epoch%5==0:print('Image epoch',epoch,'validation all-point NME',round(100*score,3),'best',round(100*best,3),flush=True)
        if epoch>=25 and stale>=20:break
    model.load_state_dict(state);model.eval()
    torch.save({'schema':SCHEMA,'state_dict':state,'mean':model.mean,'basis':model.basis,'best_epoch':best_epoch,'input_size':SIZE},out/'image_model.pt')
    sha=hashlib.sha256((out/'image_model.pt').read_bytes()).hexdigest()
    selection={'schema':SCHEMA,'best_epoch':best_epoch,'epochs_completed':len(history),'validation_all_nme':best,'mean_template_validation_nme':initial,'model_sha256':sha,'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['image_inputs.npz','records.json']},'PCA_components':64,'pca_train_variance_explained':float(pca.explained_variance_ratio_.sum())}
    (out/'selection_before_test.json').write_text(json.dumps(selection,indent=2))
    score,rows,pred,hidden=evaluate(model,images[te],points[te]);baseline=ImageMeshNet(mean,basis).eval();base_score,base_rows,_,_=evaluate(baseline,images[te],points[te])
    by={}
    for case in CASES:
        r=[v for v in rows if v['case']==case];b=[v for v in base_rows if v['case']==case];h=[v['hidden_nme'] for v in r if v['hidden_nme'] is not None]
        by[case]={'cases':len(r),'mean_all_nme':float(np.mean([v['all_nme'] for v in r])),'mean_template_all_nme':float(np.mean([v['all_nme'] for v in b])),'scorable_hidden_cases':len(h),'mean_hidden_nme':float(np.mean(h)) if h else None}
    assert sha==hashlib.sha256((out/'image_model.pt').read_bytes()).hexdigest()
    restored=load_image_model(out);a=predict_image(restored,Image.fromarray(images[te[0]]));b=predict_image(restored,Image.fromarray(images[te[1]]));different=float(np.max(np.abs(a-b)))
    assert a.shape==(478,2) and np.isfinite(a).all() and different>1e-4
    report={**selection,'counts':{s:len(v) for s,v in splits.items()},'history':history,'test_all_nme':score,'mean_template_test_all_nme':base_score,'test':by,'checks':{'actual_fitted_reload':True,'pixels_change_output':True,'no_landmark_coordinates_supplied_at_inference':True,'weights_frozen_during_test':True},'task':'Photograph pixels to a complete 478-point 2D landmark estimate. No supplied landmarks, MediaPipe call, external face detector or occlusion mask needed for prediction.','limitations':['Targets are full-image MediaPipe pseudo-labels, not independent manual 478-point anatomy.','128-pixel, 1000-photograph research prototype; one main face expected. No verified face-presence or multi-face target selection.','Synthetic opaque occlusions; natural occlusion, extreme profiles and arbitrary photos are not validated.','Source photographs are disjoint but identities/pretraining overlap unknown; source cohorts were previously used in development.','No skin/texture synthesis, identity recognition or metrically correct 3D surface.']}
    (out/'metrics.json').write_text(json.dumps(report,indent=2));(out/'per_case.json').write_text(json.dumps(rows,indent=2))
    np.savez_compressed(out/'examples.npz',images=images[te[:6]],target=points[te[:6]],prediction=pred[:,:6],hidden=hidden[:,:6],cases=np.asarray(CASES))
    print('IMAGE_MODEL_TRAINING_COMPLETE',json.dumps({'best_epoch':best_epoch,'test_all_nme':score,'template_test_all_nme':base_score,'test':by,'checks':report['checks'],'sha256':sha},indent=2),flush=True)
    return report

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['train','predict']);parser.add_argument('--data',default='data/private/image_mesh');parser.add_argument('--model',default='runs/image_mesh');parser.add_argument('--image');parser.add_argument('--output');parser.add_argument('--epochs',type=int,default=80);args=parser.parse_args()
    if args.command=='train':train_image_model(args.data,args.output or args.model,args.epochs)
    else:
        if not args.image or not args.output:parser.error('predict requires --image and --output')
        model=load_image_model(args.model)
        with Image.open(args.image) as image:points=predict_image(model,image)
        np.savez_compressed(args.output,prediction=points);print('Predicted 478 2D positions from image pixels')
