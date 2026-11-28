"""Shared, reference-qualified 2D evaluation, masking and calibration. No torch dependency."""
import json,hashlib
from pathlib import Path
import numpy as np

N=478
TRAIN_SHAPES=('ellipse','rectangle','half','scattered')
HELDOUT_SHAPES=('diagonal','double_blob')
REGIONS={'eyes':[33,133,263,362],'brows':[70,105,300,334],'nose':[1,4,168],
         'mouth':[13,14,61,291],'jaw':[152,172,397],'left':[234],'right':[454]}
BENCHMARK=(('rectangle','mouth',.2),('ellipse','eyes',.35),('half','left',.5),
           ('ellipse','jaw',.65),('scattered','nose',.1),
           ('diagonal','nose',.35),('double_blob','eyes',.5))

def iod(p):
    p=np.asarray(p);d=np.linalg.norm((p[...,33,:]+p[...,133,:])/2-(p[...,263,:]+p[...,362,:])/2,axis=-1)
    if not np.isfinite(d).all() or np.any(d<1e-6):raise ValueError('Invalid reference eye separation')
    return d

def weighted_similarity(template,observed,weights):
    """Fit template to observations; no reflection. Never inspect zero-weight positions."""
    a=np.asarray(template,dtype=float);b=np.asarray(observed,dtype=float);w=np.asarray(weights,dtype=float).copy()
    ok=np.isfinite(b).all(1)&np.isfinite(w)&(w>0);w=np.where(ok,w,0)
    if ok.sum()<3:raise ValueError('At least three weighted finite observations required')
    a=a[ok];b=b[ok];w=w[ok];w=w/w.sum();ac=(a*w[:,None]).sum(0);bc=(b*w[:,None]).sum(0)
    x=a-ac;y=b-bc;u,s,vt=np.linalg.svd(x.T@(w[:,None]*y));correction=np.diag([1.,np.linalg.det(u@vt)])
    rotation=u@correction@vt;variance=(w*(x*x).sum(1)).sum()
    if variance<1e-10:raise ValueError('Degenerate observed configuration')
    scale=(s*np.diag(correction)).sum()/variance
    return (np.asarray(template)-ac)@(scale*rotation)+bc

def training_template(points):
    """Procrustes mean, fitted exclusively on supplied training records."""
    ref=np.asarray(points[0],float);ref=(ref-ref.mean(0))/iod(ref)
    for _ in range(4):
        ref=np.mean([weighted_similarity(p,ref,np.ones(N)) for p in points],axis=0)
        ref=(ref-ref.mean(0))/iod(ref)
    return ref.astype('float32')

def image_template(points):
    return np.mean(np.asarray(points),axis=0)

def pixel_occluder(template,shape,region,fraction,rng,size=128):
    """Choose occluder using TRAINING template, never the test photo's reference points.

    fraction is nominal template coverage, not a promise about any actual photo.
    Hidden membership on the actual photo is computed separately for labels/scoring.
    """
    if not .05<=fraction<=.70:raise ValueError('Nominal fraction must be 5–70%')
    t=np.asarray(template);center=t[REGIONS[region]].mean(0);yy,xx=np.mgrid[:size,:size];grid=np.stack([(xx+.5)/size,(yy+.5)/size],-1)
    def distance(q,c):
        delta=(q-c)/np.array([1.,.7])
        if shape=='rectangle':return np.abs(delta).max(-1)
        if shape=='half':return q[...,0] if region=='left' else -q[...,0]
        if shape=='diagonal':return np.abs((q-c)[...,1]-.7*(q-c)[...,0])
        if shape=='double_blob':
            c2=c+np.array([.15,.10]);return np.minimum(np.linalg.norm(delta,axis=-1),np.linalg.norm((q-c2)/[1.,.7],axis=-1))
        return np.linalg.norm(delta,axis=-1)
    if shape=='scattered':
        ids=rng.choice(N,max(1,int(N*fraction)),replace=False);cover=np.zeros((size,size),bool)
        for q in t[ids]:
            x,y=np.rint(q*size).astype(int);cover[max(0,y-2):min(size,y+3),max(0,x-2):min(size,x+3)]=True
        return cover
    if shape not in TRAIN_SHAPES+HELDOUT_SHAPES:raise ValueError('Unknown occluder')
    threshold=np.quantile(distance(t,center),fraction)
    return distance(grid,center)<=threshold

def point_visibility(points,cover):
    p=np.asarray(points);xy=np.floor(p*np.array(cover.shape[::-1])).astype(int)
    valid=(p>=0).all(1)&(p<1).all(1);xy[:,0]=xy[:,0].clip(0,cover.shape[1]-1);xy[:,1]=xy[:,1].clip(0,cover.shape[0]-1)
    return (~cover[xy[:,1],xy[:,0]])&valid

def paste_occluder(image,cover):
    a=np.asarray(image).copy();a[cover]=[45,50,57];return a

def structured_point_dropout(template,rng):
    """Exactly 5–70% selected indices, ranked on a training template only."""
    t=np.asarray(template);count=int(rng.integers(int(np.ceil(.05*N)),int(np.floor(.70*N))+1))
    family=str(rng.choice(['anatomical','blob','side','scattered']));region=str(rng.choice(list(REGIONS)))
    center=t[REGIONS[region]].mean(0)
    if family=='scattered':ids=rng.choice(N,count,replace=False)
    else:
        if family=='side':distance=t[:,0]*int(rng.choice([-1,1]))
        elif family=='blob':
            center=t[int(rng.integers(N))];distance=((t-center)**2).sum(1)
        else:distance=(((t-center)/[1.,.7])**2).sum(1)
        ids=np.argsort(distance,kind='stable')[:count]
    keep=np.ones(N,bool);keep[ids]=False;return keep,family,region

def reference_metrics(prediction,reference,visible):
    pred=np.asarray(prediction);ref=np.asarray(reference);v=np.asarray(visible,dtype=bool)
    if pred.shape!=(N,2) or ref.shape!=(N,2) or v.shape!=(N,) or not np.isfinite(pred).all():raise ValueError('Expected finite 478×2 predictions/reference and mask')
    error=np.linalg.norm(pred-ref,axis=-1)/iod(ref)
    return {'all_nme':float(error.mean()),'visible_nme':float(error[v].mean()) if v.any() else None,
            'hidden_nme':float(error[~v].mean()) if (~v).any() else None,
            'visible_count':int(v.sum()),'hidden_count':int((~v).sum())}

def wilson(successes,count,z=1.959963984540054):
    if count==0:return None
    p=successes/count;den=1+z*z/count;c=(p+z*z/(2*count))/den
    h=z*np.sqrt(p*(1-p)/count+z*z/(4*count*count))/den
    return [float(max(0,c-h)),float(min(1,c+h))]

def conformal_quantile(photo_scores,alpha=.1):
    """Split conformal rank. One score per calibration photo, not per correlated point."""
    a=np.asarray(photo_scores,float);n=len(a);k=int(np.ceil((n+1)*(1-alpha)))
    if a.ndim!=1 or not n or not np.isfinite(a).all() or not 0<alpha<1:raise ValueError('Invalid calibration scores')
    if k>n:raise ValueError('Too few independent calibration groups for requested coverage')
    return float(np.sort(a)[k-1])

def uncertainty_score(mean,sigma,target):
    if np.any(np.asarray(sigma)<=0):raise ValueError('Uncertainty must be positive')
    return np.sqrt((((np.asarray(mean)-target)/sigma)**2).sum(-1))

def fit_temperature(logits,visible):
    """Scalar fit on calibration predictions only; quality still needs held-out measurement."""
    z=np.asarray(logits,float);y=np.asarray(visible,float)
    candidates=np.geomspace(.25,8,41)
    loss=[np.mean(np.logaddexp(0,z/t)-y*z/t) for t in candidates]
    return float(candidates[int(np.argmin(loss))])

def calibrated_visibility(logits,temperature):return 1/(1+np.exp(-np.clip(np.asarray(logits)/temperature,-40,40)))

def sigma_scale(mean,sigma,target):
    return float(np.clip(np.sqrt(np.mean(((np.asarray(mean)-target)/sigma)**2)),.25,8.))

def grouped_folds(records,n_folds=5):
    """Prefer identity/session; otherwise use an explicitly weaker source-photo proxy.

    Connected components retain groups sharing *any* identity/session/photo/hash key.
    Unknown identities never get invented. Assignment is stable across row ordering.
    """
    if n_folds<2:raise ValueError('Need at least two folds')
    parents=list(range(len(records)))
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    seen={}
    for i,r in enumerate(records):
        for field in ['identity_id','session_id','source_photo_id','image_sha256','image_md5']:
            value=r.get(field)
            if value:
                key=(field,str(value))
                if key in seen:parents[find(i)]=find(seen[key])
                seen[key]=i
    groups={}
    for i,r in enumerate(records):groups.setdefault(find(i),[]).append(i)
    if len(groups)<n_folds:raise ValueError('Not enough disjoint groups')
    sizes=np.zeros(n_folds,int);result=np.zeros(len(records),int)
    ordered=sorted(groups.values(),key=lambda ids:(-len(ids),min(str(records[i]['image_id']) for i in ids)))
    for ids in ordered:
        f=int(np.argmin(sizes));result[ids]=f;sizes[f]+=len(ids)
    return result

def audit_splits(records):
    for field in ['identity_id','session_id','source_photo_id','image_sha256','image_md5']:
        seen={}
        for r in records:
            val=r.get(field)
            if val and val in seen and seen[val]!=r['split']:raise ValueError(f'{field} crosses dataset splits')
            if val:seen[val]=r['split']
    return {'identity_disjoint_verified':all(bool(r.get('identity_id')) for r in records),
            'grouping':'identity/session when available; otherwise source-photo and exact-hash proxy',
            'natural_visibility_verified':False,'pose_buckets':'not reported: no verified pose labels'}

def summarize(rows,bootstrap=500):
    """Macro per-photo NME and photo-cluster bootstrap CI, including repeated mask views."""
    groups={}
    for r in rows:groups.setdefault((r['method'],r['condition']),[]).append(r)
    report={};rng=np.random.default_rng(478)
    for (method,condition),rr in groups.items():
        item={'views':len(rr),'photos':len(set(r['photo_id'] for r in rr))}
        for metric in ['all_nme','visible_nme','hidden_nme']:
            per={}
            for r in rr:
                if r[metric] is not None:per.setdefault(r['photo_id'],[]).append(r[metric])
            a=np.asarray([np.mean(v) for v in per.values()]);item[metric]=float(a.mean()) if len(a) else None
            item[metric+'_photos']=len(a)
            item[metric+'_ci95']=np.quantile(a[rng.integers(len(a),size=(bootstrap,len(a)))].mean(1),[.025,.975]).tolist() if len(a)>1 else None
        report.setdefault(method,{})[condition]=item
    return report

def write_json(path,payload):
    Path(path).write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')

def paired_improvement(rows,method='pipeline',baseline='oracle_aligned_mean',metric='hidden_nme'):
    """Positive = lower error than baseline. Pair cases, then bootstrap whole photos."""
    def index(name):return {(r['photo_id'],r['condition']):r[metric] for r in rows if r['method']==name and r[metric] is not None}
    a=index(method);b=index(baseline);per={}
    for key in sorted(a.keys()&b.keys()):per.setdefault(key[0],[]).append(b[key]-a[key])
    values=np.asarray([np.mean(v) for v in per.values()]);n=len(values)
    if not n:return {'photos':0,'improvement':None,'ci95':None,'clearly_better':False}
    rng=np.random.default_rng(478);ci=np.quantile(values[rng.integers(n,size=(1000,n))].mean(1),[.025,.975]).tolist()
    return {'method':method,'baseline':baseline,'metric':metric,'photos':n,'paired_views':sum(len(v) for v in per.values()),'improvement':float(values.mean()),'ci95':ci,'clearly_better':bool(ci[0]>0),
            'qualification':'Photo-cluster exploratory interval; unknown repeated identities and development reuse limit inference.'}
