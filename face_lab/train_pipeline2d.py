"""Separate detector/OOF/completion training and frozen, shared 2D evaluation."""
from pathlib import Path
import argparse,copy,hashlib,json,random,time
import numpy as np
import torch
from torch import nn
from .image_mesh import tensor_images
from .protocol2d import (N,BENCHMARK,TRAIN_SHAPES,HELDOUT_SHAPES,REGIONS,iod,weighted_similarity,
    training_template,image_template,pixel_occluder,point_visibility,paste_occluder,
    reference_metrics,conformal_quantile,uncertainty_score,fit_temperature,calibrated_visibility,structured_point_dropout,
    sigma_scale,grouped_folds,audit_splits,summarize,wilson,write_json)
from .uncertain2d import (SCHEMA,RefinedDetector,SoftCompletion,detector_loss,gaussian_nll,
    correlated_noise,oracle_inputs,load_pipeline)

def fit_decoder(points):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):p=PCA(n_components=min(64,len(points)-1),svd_solver='full').fit(points.reshape(len(points),-1))
    return p.mean_.astype('float32'),(p.components_*np.sqrt(p.explained_variance_)[:,None]).astype('float32')

def training_view(image,points,template,rng,clean=False):
    if clean or rng.random()<.2:return image.copy(),np.ones(N,bool)
    shape=str(rng.choice(TRAIN_SHAPES));region=str(rng.choice(list(REGIONS)));fraction=float(rng.uniform(.05,.70))
    cover=pixel_occluder(template,shape,region,fraction,rng)
    return paste_occluder(image,cover),point_visibility(points,cover)

def fixed_views(images,points,template,conditions=BENCHMARK):
    for i,(image,p) in enumerate(zip(images,points)):
        for j,(shape,region,fraction) in enumerate(conditions):
            cover=pixel_occluder(template,shape,region,fraction,np.random.default_rng(478000+i*31+j))
            yield i,j,paste_occluder(image,cover),point_visibility(p,cover)

def tensor(a):return torch.as_tensor(np.asarray(a),dtype=torch.float32)

def detector_validation(det,images,points,template):
    det.eval();values=[]
    with torch.no_grad():
        # Held-out mask geometries never enter checkpoint selection.
        for i,j,image,v in fixed_views(images,points,template,BENCHMARK[:5]):
            p=det(tensor_images(image[None]))['mean'][0].numpy()
            values.append(reference_metrics(p,points[i],v)['all_nme'])
    return float(np.mean(values))

def train_detector(images,points,epochs,seed,selection=None):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);mean,basis=fit_decoder(points)
    det=RefinedDetector(mean,basis);template=image_template(points);optimizer=torch.optim.AdamW(det.parameters(),lr=5e-4,weight_decay=.005)
    best=float('inf');state=None;history=[]
    for epoch in range(epochs):
        det.train();losses=[]
        for ids in np.array_split(rng.permutation(len(images)),max(1,int(np.ceil(len(images)/24)))):
            views=[training_view(images[i],points[i],template,rng,clean=epoch<2) for i in ids]
            x=tensor_images([r[0] for r in views]);y=tensor(points[ids]);visible=tensor([r[1] for r in views])
            # Mild photometric changes do not alter the geometric reference.
            x=(x*float(rng.uniform(.85,1.15))+float(rng.uniform(-.08,.08))).clamp(-1,1)
            loss=detector_loss(det(x),y,visible);optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(det.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
        row={'epoch':epoch+1,'loss':float(np.mean(losses))}
        if selection is not None:
            score=detector_validation(det,*selection,template);row['selection_all_nme']=score
            if score<best:best=score;state=copy.deepcopy(det.state_dict())
        history.append(row)
        if (epoch+1)%3==0 or epoch==epochs-1:print('Detector epoch',epoch+1,'loss',round(row['loss'],4),'selection',row.get('selection_all_nme'),flush=True)
    if state is not None:det.load_state_dict(state)
    return det.eval(),mean,basis,history

def predict_batch(det,images):
    det.eval()
    with torch.no_grad():return {k:v.detach().numpy() for k,v in det(tensor_images(images)).items()}

def make_oof(images,points,records,nfolds,epochs,views=3):
    folds=grouped_folds(records,nfolds);cache={k:[] for k in ['mean','sigma','logits','visible','image_index','view_index','fold']};audit=[]
    for fold in range(nfolds):
        tr=np.where(folds!=fold)[0];held=np.where(folds==fold)[0]
        print('OOF detector',fold+1,'/',nfolds,'train',len(tr),'held-out',len(held),flush=True)
        # Each fold has a newly initialized CNN and decoder fitted on fold TRAIN only.
        det,_,_,history=train_detector(images[tr],points[tr],epochs,47800+fold)
        template=image_template(points[tr]);rng=np.random.default_rng(92000+fold)
        for index in held:
            for view in range(views):
                image,visible=training_view(images[index],points[index],template,rng,clean=view==0)
                prediction=predict_batch(det,image[None])
                for key in ['mean','sigma','logits']:cache[key].append(prediction[key][0])
                cache['visible'].append(visible);cache['image_index'].append(index);cache['view_index'].append(view);cache['fold'].append(fold)
                # Store the actual occluded view for stage two. It receives no full-image pixels.
                cache.setdefault('images',[]).append(image)
        audit.append({'fold':fold,'train_image_ids':[records[i]['image_id'] for i in tr],
                      'heldout_image_ids':[records[i]['image_id'] for i in held],
                      'fresh_random_initialization':True,'fold_train_only_PCA':True,'history':history})
        del det
    result={k:np.asarray(v) for k,v in cache.items()};return result,audit

def calibrate_oof(cache,points,nfolds):
    """Cross-fit scalar visibility temperature and Gaussian scale across OOF groups."""
    v=np.empty_like(cache['logits']);sd=np.empty_like(cache['sigma']);audit=[]
    target=points[cache['image_index']]
    for fold in range(nfolds):
        fit=cache['fold']!=fold;held=~fit
        temp=fit_temperature(cache['logits'][fit],cache['visible'][fit]);scale=sigma_scale(cache['mean'][fit],cache['sigma'][fit],target[fit])
        v[held]=calibrated_visibility(cache['logits'][held],temp);sd[held]=cache['sigma'][held]*scale
        audit.append({'heldout_fold':fold,'temperature':temp,'sigma_scale':scale})
    final_temp=fit_temperature(cache['logits'],cache['visible']);final_scale=sigma_scale(cache['mean'],cache['sigma'],target)
    return v,sd,{'temperature':final_temp,'detector_sigma_scale':final_scale,'crossfit':audit}

def completion_validation(comp,det,images,points,template,cal):
    comp.eval();values=[]
    with torch.no_grad():
        for i,j,image,v in fixed_views(images,points,template,BENCHMARK[:5]):
            x=tensor_images(image[None]);d=det(x);c=comp(x,d['mean'],torch.sigmoid(d['logits']/cal['temperature']),d['sigma']*cal['detector_sigma_scale'])
            values.append(reference_metrics(c['mean'][0].numpy(),points[i],v)['all_nme'])
    return float(np.mean(values))

def train_completion(cache,points,template,visibility,sigma,epochs,det,selection,cal):
    torch.manual_seed(478222);rng=np.random.default_rng(478222);comp=SoftCompletion(template);optimizer=torch.optim.AdamW(comp.parameters(),lr=4e-4,weight_decay=.005)
    history=[];best=float('inf');state=None
    # Detector weights are never part of this optimizer and remain frozen.
    for p in det.parameters():p.requires_grad_(False)
    before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in det.parameters())).hexdigest()
    for epoch in range(epochs):
        comp.train();losses=[]
        for ids in np.array_split(rng.permutation(len(cache['mean'])),max(1,int(np.ceil(len(cache['mean'])/24)))):
            p=cache['mean'][ids].copy();v=visibility[ids].copy();s=sigma[ids].copy()
            for k in range(len(ids)):
                if rng.random()<.5:p[k]=correlated_noise(p[k],rng,float(rng.uniform(.003,.025)))
                if rng.random()<.3:
                    # Additional variable-count contiguous point dropout. No target geometry.
                    keep,_,_=structured_point_dropout(image_template(points),rng);v[k,~keep]=0;s[k,~keep]=.25
            x=tensor_images(cache['images'][ids]);target=tensor(points[cache['image_index'][ids]])
            c=comp(x,tensor(p),tensor(v),tensor(s));loss=gaussian_nll(c['mean'],c['sigma'],target)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(comp.parameters(),2);optimizer.step();losses.append(float(loss.detach()))
        score=completion_validation(comp,det,*selection,image_template(points),cal);history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'selection_all_nme':score})
        if score<best:best=score;state=copy.deepcopy(comp.state_dict())
        if (epoch+1)%3==0 or epoch==epochs-1:print('Completion epoch',epoch+1,'selection NME',round(100*score,3),flush=True)
    comp.load_state_dict(state);after=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in det.parameters())).hexdigest();assert before==after
    return comp.eval(),history

def fit_intervals(det,comp,images,points,template,cal):
    # Max score over all landmarks and the five in-protocol masks yields one score/photo.
    scores={'detector':np.zeros(len(images)),'completion':np.zeros(len(images))}
    with torch.no_grad():
        for i,j,image,v in fixed_views(images,points,template,BENCHMARK[:5]):
            x=tensor_images(image[None]);d=det(x);c=comp(x,d['mean'],torch.sigmoid(d['logits']/cal['temperature']),d['sigma']*cal['detector_sigma_scale'])
            for name,result,scale in [('detector',d,cal['detector_sigma_scale']),('completion',c,1.)]:
                scores[name][i]=max(scores[name][i],float(uncertainty_score(result['mean'][0].numpy(),result['sigma'][0].numpy()*scale,points[i]).max()))
    return {name+'_conformal_q90':conformal_quantile(value,.1) for name,value in scores.items()}

def evaluate_frozen(det,comp,images,points,records,template,mean_template,cal):
    rows=[];coverage=[];examples=[]
    with torch.no_grad():
        for i,j,image,v in fixed_views(images,points,template):
            x=tensor_images(image[None]);d=det(x);visibility=torch.sigmoid(d['logits']/cal['temperature']);sigma=d['sigma']*cal['detector_sigma_scale'];c=comp(x,d['mean'],visibility,sigma)
            partial=np.full((N,2),np.nan,dtype='float32');partial[v]=points[i,v]
            ox,ov,os=oracle_inputs(partial,v,mean_template,fallback=template);oracle=comp(x,tensor(ox[None]),tensor(ov[None]),tensor(os[None]))
            aligned=weighted_similarity(mean_template,partial,v.astype(float)) if v.sum()>=3 else template
            shape,region,fraction=BENCHMARK[j];condition=shape+'_'+region+'_'+str(fraction);held=shape in HELDOUT_SHAPES
            common={'photo_id':records[i]['image_id'],'condition':condition,'heldout_shape':held,'nominal_template_fraction':fraction,'oracle_fit_fallback':bool(v.sum()<3)}
            methods={'detector':d['mean'][0].numpy(),'pipeline':c['mean'][0].numpy(),
                     'oracle_completion':oracle['mean'][0].numpy(),'oracle_aligned_mean':aligned,
                     'detector_weighted_mean':c['baseline'][0].numpy()}
            for method,p in methods.items():rows.append({**common,'method':method,**reference_metrics(p,points[i],v)})
            for name,result,scale,q in [('detector',d,cal['detector_sigma_scale'],cal['detector_conformal_q90']),('pipeline',c,1.,cal['completion_conformal_q90'])]:
                error=uncertainty_score(result['mean'][0].numpy(),result['sigma'][0].numpy()*scale,points[i]);inside=error<=q
                coverage.append({**common,'method':name,'all_simultaneous':bool(inside.all()),
                    'visible_simultaneous':bool(inside[v].all()) if v.any() else None,
                    'hidden_simultaneous':bool(inside[~v].all()) if (~v).any() else None,
                    'pointwise_fraction':float(inside.mean()),'mean_sigma':float((result['sigma'][0]*scale).mean()),
                    'visibility_brier':float(np.mean((visibility[0].numpy()-v)**2))})
            if i<4 and j in [0,2,5]:examples.append({'image':image,'reference':points[i],'visible':v,'detector':methods['detector'],'pipeline':methods['pipeline'],'sigma':c['sigma'][0].numpy(),'condition':condition})
    report={}
    for method in ['detector','pipeline']:
        for condition in sorted(set(r['condition'] for r in coverage)):
            rr=[r for r in coverage if r['method']==method and r['condition']==condition];summary={'photos':len(rr),'pointwise_mean_fraction':float(np.mean([r['pointwise_fraction'] for r in rr])),
                'mean_sigma_letterbox_fraction':float(np.mean([r['mean_sigma'] for r in rr])),'synthetic_visibility_brier':float(np.mean([r['visibility_brier'] for r in rr]))}
            for key in ['all_simultaneous','visible_simultaneous','hidden_simultaneous']:
                values=[r[key] for r in rr if r[key] is not None];success=sum(values);count=len(values)
                summary[key]={'covered_photos':success,'scorable_photos':count,'coverage':success/count if count else None,'wilson_ci95':wilson(success,count)}
            report.setdefault(method,{})[condition]=summary
    return rows,coverage,report,examples

def run(data,output,folds=5,fold_epochs=12,detector_epochs=24,completion_epochs=24,smoke=False,detector_only=False,resume_detector=None):
    started=time.time();out=Path(output)
    if (out/'pipeline2d.pt').exists():raise ValueError('Choose a new output directory; existing trained runs are preserved')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);random.seed(478);np.random.seed(478);torch.manual_seed(478)
    root=Path(data);a=np.load(root/'image_inputs.npz',allow_pickle=False);images=a['images'];points=a['points'];records=json.loads((root/'records.json').read_text())
    assert images.shape==(len(records),128,128,3) and points.shape==(len(records),478,2)
    audit=audit_splits(records);splits={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','validation','test']}
    if smoke:
        splits={s:ids[:n] for (s,ids),n in zip(splits.items(),[96,30,30])};folds=3;fold_epochs=1;detector_epochs=2;completion_epochs=2
    tr=splits['train'];va=splits['validation'];te=splits['test'];validation_records=[records[i] for i in va]
    # Reserve disjoint selection/calibration groups before training anything.
    vf=grouped_folds(validation_records,2);sel=va[vf==0];calids=va[vf==1]
    protocol={'schema':SCHEMA,'mode':'smoke-only-not-an-accuracy-study' if smoke else 'development-benchmark',
      'counts':{'train':len(tr),'selection':len(sel),'calibration':len(calids),'test':len(te)},'audit':audit,
      'training_shapes':TRAIN_SHAPES,'heldout_shapes':HELDOUT_SHAPES,'benchmark':BENCHMARK,
      'folds':folds,'fold_epochs':fold_epochs,'detector_epochs':detector_epochs,'completion_epochs':completion_epochs,
      'normalization':'same full-image MediaPipe reference eye-center distance for every method',
      'calibration_scope':'90% photo-level simultaneous ellipses over 478 points and the five training-family mask conditions. Held-out shapes are distribution-shift diagnostics; no coverage guarantee. Unknown repeated identities limit exchangeability.',
      'labels':'Agreement with full-image MediaPipe pseudo-labels; synthetic added-occluder visibility only',
      'joint_fine_tuning':False,'existing_global_detector_used_for_OOF':False,
      'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['image_inputs.npz','records.json']}}
    protocol['train_ids']=[records[i]['image_id'] for i in tr]
    write_json(out/'protocol_before_training.json',protocol)
    print('SEPARATE 2D PIPELINE',protocol['counts'],protocol['mode'],flush=True)
    training_records=[records[i] for i in tr]
    if resume_detector is None:
        cache,fold_audit=make_oof(images[tr],points[tr],training_records,folds,fold_epochs)
        write_json(out/'oof_audit.json',fold_audit)
        visibility,sigma,cal=calibrate_oof(cache,points[tr],folds)
        # Final detector is independently trained on complete TRAIN only.
        det,mean,basis,dh=train_detector(images[tr],points[tr],detector_epochs,478999,selection=(images[sel],points[sel]))
        packed=np.packbits(np.any(cache['images']!=images[tr][cache['image_index']],axis=-1).reshape(len(cache['images']),-1),axis=1)
        np.savez_compressed(out/'oof_predictions.npz',**{k:v for k,v in cache.items() if k!='images'},occluder_bits=packed,calibrated_visibility=visibility,calibrated_sigma=sigma)
    else:
        previous=Path(resume_detector);prior_protocol=json.loads((previous/'protocol_before_training.json').read_text())
        assert protocol['source_sha256']==prior_protocol['source_sha256'] and protocol['train_ids']==prior_protocol['train_ids']
        stored=np.load(previous/'oof_predictions.npz',allow_pickle=False);cache={k:stored[k] for k in stored.files if k not in ['occluder_bits','calibrated_visibility','calibrated_sigma']}
        covers=np.unpackbits(stored['occluder_bits'],axis=1,count=128*128).reshape(-1,128,128).astype(bool)
        cache['images']=np.asarray([paste_occluder(images[tr][i],cover) for i,cover in zip(cache['image_index'],covers)])
        visibility=stored['calibrated_visibility'];sigma=stored['calibrated_sigma']
        saved=torch.load(previous/'detector2d.pt',map_location='cpu',weights_only=True)
        mean=saved['mean'];basis=saved['basis'];det=RefinedDetector(mean,basis);det.load_state_dict(saved['state_dict']);det.eval();cal=saved['calibration'];dh=saved['history']
        write_json(out/'resumed_detector.json',{'directory':str(previous),'sha256':hashlib.sha256((previous/'detector2d.pt').read_bytes()).hexdigest(),'detector_retrained':False})
    torch.save({'schema':SCHEMA+'-detector','mean':torch.as_tensor(mean),'basis':torch.as_tensor(basis),'state_dict':det.state_dict(),'calibration':cal,'history':dh},out/'detector2d.pt')
    if detector_only:
        print('DETECTOR_STAGE_COMPLETE; completion has not trained. OOF cache saved for separate stage two.',flush=True)
        return {'protocol':protocol,'detector_only':True}
    template=training_template(points[tr]);frame_template=image_template(points[tr])
    comp,ch=train_completion(cache,points[tr],template,visibility,sigma,completion_epochs,det,(images[sel],points[sel]),cal)
    cal.update(fit_intervals(det,comp,images[calids],points[calids],frame_template,cal));cal['scope']=protocol['calibration_scope']
    torch.save({'schema':SCHEMA+'-completion','template':torch.tensor(template),'state_dict':comp.state_dict(),'history':ch},out/'completion2d.pt')
    write_json(out/'selection_and_calibration_before_test.json',{'detector_history':dh,'completion_history':ch,'calibration':cal,
        'selection_ids':[records[i]['image_id'] for i in sel],'calibration_ids':[records[i]['image_id'] for i in calids]})
    torch.save({'schema':SCHEMA,'mean':torch.tensor(mean),'basis':torch.tensor(basis),'template':torch.tensor(template),
                'detector':det.state_dict(),'completion':comp.state_dict(),'calibration':cal},out/'pipeline2d.pt')
    sha=hashlib.sha256((out/'pipeline2d.pt').read_bytes()).hexdigest()
    # Reload the serialized pipeline for all final scores. Test labels are used only below.
    det,comp,cal=load_pipeline(out)
    rows,coverage,cr,examples=evaluate_frozen(det,comp,images[te],points[te],[records[i] for i in te],frame_template,template,cal)
    assert hashlib.sha256((out/'pipeline2d.pt').read_bytes()).hexdigest()==sha
    write_json(out/'per_case.json',rows);write_json(out/'coverage_cases.json',coverage)
    np.savez_compressed(out/'examples.npz',**{k:np.asarray([r[k] for r in examples]) for k in examples[0]})
    report={'protocol':protocol,'metrics':summarize(rows),'coverage':cr,'model_sha256':sha,
      'runtime_seconds':time.time()-started,'checks':{'detector_frozen_during_completion_training':True,'no_landmark_inputs_at_deployed_inference':True,'test_checkpoint_hash_unchanged':True},
      'interpretation':'Prototype teacher-agreement benchmark. No anatomical, clinical, natural-visibility, pose, identity-independent or 3D accuracy established. No claim the pipeline beats either baseline.'}
    write_json(out/'metrics.json',report);print('PIPELINE_2D_COMPLETE',json.dumps({'model_sha256':sha,'seconds':report['runtime_seconds'],'mode':protocol['mode']}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='data/private/image_mesh');p.add_argument('--output',default='runs/uncertain2d');p.add_argument('--smoke',action='store_true');p.add_argument('--detector-only',action='store_true');p.add_argument('--resume-detector');a=p.parse_args();run(a.data,a.output,smoke=a.smoke,detector_only=a.detector_only,resume_detector=a.resume_detector)
