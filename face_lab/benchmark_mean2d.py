"""Run the shared protocol's privileged visible-reference mean-face baseline first."""
from pathlib import Path
import argparse,json
import numpy as np
from .protocol2d import (BENCHMARK,HELDOUT_SHAPES,training_template,image_template,pixel_occluder,
    point_visibility,weighted_similarity,reference_metrics,audit_splits,summarize,write_json)

def run(data,output):
    root=Path(data);points=np.load(root/'image_inputs.npz',allow_pickle=False)['points'];records=json.loads((root/'records.json').read_text())
    audit=audit_splits(records);train=[i for i,r in enumerate(records) if r['split']=='train'];test=[i for i,r in enumerate(records) if r['split']=='test']
    template=training_template(points[train]);frame=image_template(points[train]);rows=[]
    for index,i in enumerate(test):
        for j,(shape,region,fraction) in enumerate(BENCHMARK):
            cover=pixel_occluder(frame,shape,region,fraction,np.random.default_rng(478000+index*31+j));v=point_visibility(points[i],cover)
            partial=np.full((478,2),np.nan);partial[v]=points[i,v]
            prediction=weighted_similarity(template,partial,v.astype(float)) if v.sum()>=3 else frame
            rows.append({'method':'oracle_aligned_mean','photo_id':records[i]['image_id'],'condition':shape+'_'+region+'_'+str(fraction),'heldout_shape':shape in HELDOUT_SHAPES,'nominal_template_fraction':fraction,'oracle_fit_fallback':bool(v.sum()<3),**reference_metrics(prediction,points[i],v)})
    out=Path(output);out.mkdir(parents=True,exist_ok=True);write_json(out/'per_case.json',rows)
    report={'audit':audit,'qualification':'Agreement with MediaPipe labels. Privileged baseline uses reference-visible coordinates only; never hidden reference coordinates. Not deployment input.','metrics':summarize(rows)}
    write_json(out/'metrics.json',report);print('Mean baseline:',len(test),'photos,',len(rows),'views');return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='data/private/image_mesh');p.add_argument('--output',default='runs/mean_baseline2d');a=p.parse_args();run(a.data,a.output)
