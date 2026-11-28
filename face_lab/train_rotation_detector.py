"""Train ONLY our new image detector. Keep completion frozen; no 3D or hidden-label crop input."""
from pathlib import Path
import os,json,hashlib,copy,time,argparse
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from .rotation_geometry import rotate_view,reference_roi,to_crop,SIZE
from .rotation_detector import (SCHEMA,FaceLocalizer,CropLandmarker,images_tensor,crop_images,
    points_to_crop,forward_detector,load_detector)
from .protocol2d import (BENCHMARK,TRAIN_SHAPES,REGIONS,HELDOUT_SHAPES,pixel_occluder,point_visibility,
    paste_occluder,reference_metrics,iod,audit_splits,grouped_folds,conformal_quantile,fit_temperature,
    wilson,summarize,paired_improvement,write_json)

CONDITIONS=(('clean','eyes',.05),)+BENCHMARK
SELECT=((0,0),(1,-30),(1,0),(1,30),(3,-30),(3,0),(3,30),(0,-30),(0,30))

def training_view(image,reference,mask_template,rng,roll=True):
    if rng.random()<.25:cover=np.zeros((SIZE,SIZE),bool)
    else:cover=pixel_occluder(mask_template,str(rng.choice(TRAIN_SHAPES)),str(rng.choice(list(REGIONS))),float(rng.uniform(.05,.65)),rng,size=SIZE)
    v=point_visibility(reference,cover);angle=float(rng.uniform(-55,55)) if roll else 0.
    im,p,_=rotate_view(paste_occluder(image,cover),reference,angle,cover)
    v=v&(p>=0).all(1)&(p<1).all(1);return im,p,v

def fixed_views(images,points,template,pairs):
    for i,(image,p) in enumerate(zip(images,points)):
        for case,angle in pairs:
            shape,region,fraction=CONDITIONS[case]
            cover=np.zeros((SIZE,SIZE),bool) if shape=='clean' else pixel_occluder(template,shape,region,fraction,np.random.default_rng(478000+i*31+case-1),size=SIZE)
            v=point_visibility(p,cover);masked,target,_=rotate_view(paste_occluder(image,cover),p,angle,cover)
            v=v&(target>=0).all(1)&(target<1).all(1)
            name=f'{shape}_{region}_{fraction}|roll{angle:+d}'
            yield i,name,masked,target,v,abs(angle)>55 or shape in HELDOUT_SHAPES

def batches(items,size=16):
    current=[]
    for item in items:
        current.append(item)
        if len(current)==size:yield current;current=[]
    if current:yield current

def tensor(a,device):return torch.as_tensor(np.asarray(a),dtype=torch.float32,device=device)

def score_models(loc,lm,images,points,template,device,pairs=SELECT,old=None,oracle=False):
    rows=[];examples=[];cal=[];loc.eval();lm.eval()
    with torch.no_grad():
        for batch in batches(fixed_views(images,points,template,pairs)):
            x=images_tensor([r[2] for r in batch]).to(device);new=forward_detector(loc,lm,x)
            predictions={'rotation_detector':new['mean'].cpu().numpy()}
            if old is not None:predictions['old_detector']=old(F.interpolate(x,(128,128),mode='bilinear',align_corners=False))['mean'].cpu().numpy()
            if oracle:
                rois=tensor([reference_roi(r[3]) for r in batch],device)
                predictions['oracle_reference_crop']=forward_detector(loc,lm,x,rois)['mean'].cpu().numpy()
            cov=new['covariance'].cpu().numpy();z=new['logits'].cpu().numpy()
            for k,(index,name,image,target,visible,held) in enumerate(batch):
                for method,p in predictions.items():rows.append({'photo_id':index,'condition':name,'method':method,'heldout_transform':held,**reference_metrics(p[k],target,visible)})
                delta=predictions['rotation_detector'][k]-target
                distance=np.sqrt(np.maximum(np.einsum('ni,ni->n',delta,np.linalg.solve(cov[k],delta[...,None])[...,0]),0))
                cal.append({'index':index,'condition':name,'score':float(distance.max()),'distance':distance,'visible':visible,'logits':z[k],
                            'mean_sigma':float(np.sqrt(np.diagonal(cov[k],axis1=-2,axis2=-1)).mean()),'mean':predictions['rotation_detector'][k],'covariance':cov[k]})
                if index<6 and name in ['half_left_0.5|roll+0','clean_eyes_0.05|roll+35','rectangle_mouth_0.2|roll-35']:
                    examples.append({'image':image,'reference':target,'visible':visible,'prediction':predictions['rotation_detector'][k],
                        'old_prediction':predictions.get('old_detector',predictions['rotation_detector'])[k],
                        'roi':new['roi'][k].cpu().numpy(),'condition':name,'image_index':index})
    return rows,cal,examples

def train(data,output,old_model,loc_epochs=18,epochs=28,smoke=False):
    start=time.time();out=Path(output)
    if (out/'rotation_detector.pt').exists():raise ValueError('Choose a fresh run directory; existing weights are preserved')
    out.mkdir(parents=True,exist_ok=True);root=Path(data);records=json.loads((root/'records.json').read_text());a=np.load(root/'targets.npz',allow_pickle=False);points=a['points'];template=a['benchmark_template']
    audit=audit_splits(records);splits={s:np.asarray([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','validation','test']}
    if smoke:splits={s:v[:n] for (s,v),n in zip(splits.items(),[96,30,12])};loc_epochs=1;epochs=1
    tr=splits['train'];va=splits['validation'];te=splits['test'];fold=grouped_folds([records[i] for i in va],2);selection=va[fold==0];calids=va[fold==1]
    reviews=json.loads((root/'pose_reviews.json').read_text()) if (root/'pose_reviews.json').exists() else {}
    images=[]
    for r in records:
        path=root/str(r['prepared_image']).replace('\\','/');assert hashlib.sha256(path.read_bytes()).hexdigest()==r['prepared_sha256']
        with Image.open(path) as im:images.append(np.asarray(im.convert('RGB')))
    images=np.asarray(images);assert images.shape==(len(records),SIZE,SIZE,3)
    torch.set_num_threads(2);torch.manual_seed(478256);rng=np.random.default_rng(478256);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights=np.ones(len(tr))
    for j,index in enumerate(tr):
        bucket=reviews.get(str(index),{}).get('pose_bucket','unreviewed')
        if bucket in ['turned','profile']:weights[j]=3
    weights/=weights.sum()
    protocol={'schema':SCHEMA,'mode':'software-smoke-only' if smoke else 'development-benchmark','counts':{'train':len(tr),'selection':len(selection),'calibration':len(calids),'test':len(te)},
        'audit':audit,'locator_epochs':loc_epochs,'landmarker_epochs':epochs,'device':str(device),'seed':478256,'image_resolution':256,
        'training_roll_degrees':[-55,55],'training_pose_sampling':'visually reviewed turned/profile training photos weighted 3; unreviewed photos remain weight 1',
        'test_roll_degrees':[-60,-35,0,35,60],'teacher':'MediaPipe full-image 478-point pseudo-labels; no clinical/anatomical accuracy claim',
        'crop_policy':'Own pixel localizer predicts center, square side and in-plane roll. Reference-derived crops used only for training targets and explicitly marked oracle diagnostic.',
        'completion_retrained':False,'original_test_cohort_unchanged':not smoke,'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['records.json','targets.npz','pose_reviews.json'] if (root/n).exists()}}
    write_json(out/'protocol_before_training.json',protocol);print('ROTATION IMAGE DETECTOR ONLY',protocol['counts'],str(device),flush=True)
    loc=FaceLocalizer().to(device);opt=torch.optim.AdamW(loc.parameters(),lr=7e-4,weight_decay=.005);history_loc=[];best_loc=float('inf');state_loc=None
    for epoch in range(loc_epochs):
        loc.train();losses=[]
        for ids in np.array_split(rng.choice(tr,len(tr),replace=True,p=weights),max(1,int(np.ceil(len(tr)/24)))):
            views=[training_view(images[i],points[i],template,rng) for i in ids];x=images_tensor([v[0] for v in views]).to(device);target=tensor([reference_roi(v[1]) for v in views],device);p=loc(x)
            loss=5*F.smooth_l1_loss(p[:,:2],target[:,:2])+.7*F.smooth_l1_loss(torch.log(p[:,2]),torch.log(target[:,2]))+.35*(1-torch.cos(p[:,3]-target[:,3])).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(loc.parameters(),2);opt.step();losses.append(float(loss.detach()))
        loc.eval();errors=[]
        with torch.no_grad():
            for batch in batches(fixed_views(images[selection],points[selection],template,SELECT)):
                pred=loc(images_tensor([v[2] for v in batch]).to(device));truth=tensor([reference_roi(v[3]) for v in batch],device)
                error=(pred[:,:2]-truth[:,:2]).square().mean()+.2*(torch.log(pred[:,2]/truth[:,2])).square().mean()+.2*(1-torch.cos(pred[:,3]-truth[:,3])).mean();errors.append(float(error))
        score=float(np.mean(errors));history_loc.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'selection_roi_error':score})
        if score<best_loc:best_loc=score;state_loc=copy.deepcopy(loc.state_dict())
        write_json(out/'localizer_progress.json',history_loc)
        print('Localizer epoch',epoch+1,'selection',round(score,5),flush=True)
    loc.load_state_dict(state_loc);loc.eval()
    for p in loc.parameters():p.requires_grad_(False)
    torch.save(loc.cpu().state_dict(),out/'localizer.pt');loc.to(device)
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    canonical=np.asarray([to_crop(points[i],reference_roi(points[i])) for i in tr])
    with threadpool_limits(limits=1):pca=PCA(n_components=min(64,len(tr)-1),svd_solver='full').fit(canonical.reshape(len(tr),-1))
    mean=pca.mean_.astype('float32');basis=(pca.components_*np.sqrt(pca.explained_variance_)[:,None]).astype('float32')
    lm=CropLandmarker(mean,basis).to(device);opt=torch.optim.AdamW(lm.parameters(),lr=4e-4,weight_decay=.005);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=3e-6)
    history=[];best=float('inf');state=None
    for epoch in range(epochs):
        lm.train();losses=[]
        for ids in np.array_split(rng.choice(tr,len(tr),replace=True,p=weights),max(1,int(np.ceil(len(tr)/16)))):
            views=[training_view(images[i],points[i],template,rng) for i in ids];x=images_tensor([v[0] for v in views]).to(device);target=tensor([v[1] for v in views],device);visible=tensor([v[2] for v in views],device)
            with torch.no_grad():
                roi=loc(x);truth=tensor([reference_roi(v[1]) for v in views],device)
                # Train-only ROI jitter and progressively more predicted crops. No
                # evaluation label is ever used to choose the deployed crop.
                use_truth=rng.random(len(ids))<max(0.,.8-epoch/max(1,epochs-6))
                for j in np.where(use_truth)[0]:
                    roi[j]=truth[j];roi[j,:2]+=tensor(rng.normal(0,.025,2),device)*truth[j,2];roi[j,2]*=float(rng.uniform(.9,1.15));roi[j,3]+=float(rng.normal(0,.12))
                target_crop=points_to_crop(target,roi)
            output=lm(crop_images(x,roi));distance=torch.sqrt((output['mean']-target_crop).square().sum(-1)+1e-9)
            eye=torch.linalg.norm((target_crop[:,33]+target_crop[:,133])/2-(target_crop[:,263]+target_crop[:,362])/2,dim=-1).clamp(min=.02)
            nll=(.5*((output['mean']-target_crop)/output['sigma']).square()+torch.log(output['sigma'])).sum(-1).mean()
            coarse=torch.linalg.norm(output['coarse']-target_crop,dim=-1).mean(1)/eye
            loss=(distance.mean(1)/eye).mean()+.1*nll+.2*coarse.mean()+.1*F.binary_cross_entropy_with_logits(output['logits'],visible)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(lm.parameters(),2);opt.step();losses.append(float(loss.detach()))
        scheduler.step();rows,_,_=score_models(loc,lm,images[selection],points[selection],template,device);score=float(np.mean([r['all_nme'] for r in rows]));history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'selection_all_nme':score})
        if score<best:best=score;state=copy.deepcopy(lm.state_dict())
        write_json(out/'landmarker_progress.json',history);print('256 landmark epoch',epoch+1,'selection NME',round(100*score,3),'best',round(100*best,3),flush=True)
    lm.load_state_dict(state);lm.eval();_,selection_cal,_=score_models(loc,lm,images[selection],points[selection],template,device)
    temperature=fit_temperature(np.asarray([v['logits'] for v in selection_cal]),np.asarray([v['visible'] for v in selection_cal]))
    _,cal_cases,_=score_models(loc,lm,images[calids],points[calids],template,device);photo_scores=np.zeros(len(calids))
    for r in cal_cases:photo_scores[r['index']]=max(photo_scores[r['index']],r['score'])
    cal={'temperature':temperature,'q90':conformal_quantile(photo_scores),
        'scope':'90% photo-level simultaneous ellipses for the declared synthetic tilt/mask selection protocol; teacher agreement only. Real profiles/natural occlusion/independent box hints and held-out ±60-degree tilts have no coverage guarantee.'}
    checkpoint={'schema':SCHEMA,'localizer':{k:v.cpu() for k,v in loc.state_dict().items()},'landmarker':{k:v.cpu() for k,v in lm.state_dict().items()},'mean':torch.tensor(mean),'basis':torch.tensor(basis),'calibration':cal}
    torch.save(checkpoint,out/'rotation_detector.pt');write_json(out/'selection_and_calibration_before_test.json',{'localizer_history':history_loc,'landmarker_history':history,'calibration':cal,'selection_ids':[records[i]['image_id'] for i in selection],'calibration_ids':[records[i]['image_id'] for i in calids]})
    model_sha=hashlib.sha256((out/'rotation_detector.pt').read_bytes()).hexdigest()
    # Test only after all model choices and calibration are frozen.
    loc,lm,cal=load_detector(out);loc.to(device);lm.to(device)
    from .uncertain2d import RefinedDetector
    old_path=Path(old_model)/'detector2d.pt';old_sha=hashlib.sha256(old_path.read_bytes()).hexdigest();saved=torch.load(old_path,map_location='cpu',weights_only=True)
    old=RefinedDetector(saved['mean'],saved['basis']);old.load_state_dict(saved['state_dict']);old=old.eval().to(device)
    test_pairs=[(j,angle) for angle in [-35,0,35] for j in range(len(CONDITIONS))]+[(j,angle) for angle in [-60,60] for j in [0,3]]
    rows,test_cal,examples=score_models(loc,lm,images[te],points[te],template,device,pairs=test_pairs,old=old,oracle=True)
    for r in rows:
        index=te[r['photo_id']];r['record_index']=int(index);r['pose_bucket']=reviews.get(str(index),{}).get('pose_bucket','unreviewed');r['photo_id']=records[index]['image_id']
    coverage=[]
    for r in test_cal:
        inside=r['distance']<=cal['q90'];v=r['visible'];coverage.append({'photo_id':records[te[r['index']]]['image_id'],'condition':r['condition'],'covered':bool(inside.all()),'pointwise_fraction':float(inside.mean()),'mean_sigma':r['mean_sigma'],'hidden_covered':bool(inside[~v].all()) if (~v).any() else None})
    coverage_summary={}
    for condition in sorted(set(r['condition'] for r in coverage)):
        rr=[r for r in coverage if r['condition']==condition];success=sum(r['covered'] for r in rr);coverage_summary[condition]={'photos':len(rr),'covered':success,'coverage':success/len(rr),'wilson_ci95':wilson(success,len(rr)),'mean_sigma_fraction':float(np.mean([r['mean_sigma'] for r in rr]))}
    write_json(out/'per_case.json',rows);write_json(out/'coverage_cases.json',coverage)
    if examples:np.savez_compressed(out/'examples.npz',**{k:np.asarray([r[k] for r in examples]) for k in examples[0]})
    overall=summarize([{**r,'condition':'overall'} for r in rows]);pose=summarize([{**r,'condition':r['pose_bucket']} for r in rows]);comparison=paired_improvement(rows,method='rotation_detector',baseline='old_detector')
    assert model_sha==hashlib.sha256((out/'rotation_detector.pt').read_bytes()).hexdigest() and old_sha==hashlib.sha256(old_path.read_bytes()).hexdigest()
    report={'protocol':protocol,'overall':overall,'by_condition':summarize(rows),'pose_review_diagnostics':pose,'coverage':coverage_summary,'comparison':comparison,'model_sha256':model_sha,'old_model_sha256':old_sha,'seconds':time.time()-start,
        'limitations':['Same development test cohort used in previous experiments; not pristine independent validation.','Pose buckets are coarse assistant visual reviews, not measured yaw/pitch or independent landmark validation. Unreviewed poses remain explicitly unreviewed.','Only 2D projected teacher estimates, including uncertain far-side positions.','Crop uncertainty is conditional; calibrated bounds cover total error only under the declared exchangeability/protocol assumptions.','Old completion is unchanged and must not consume this new detector without new OOF predictions and retraining.']}
    write_json(out/'metrics.json',report);print('ROTATION_DETECTOR_COMPLETE',json.dumps({'comparison':comparison,'model_sha256':model_sha,'seconds':report['seconds']}),flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--old-model',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();train(a.data,a.output,a.old_model,smoke=a.smoke)
