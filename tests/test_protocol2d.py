import numpy as np
import pytest
from face_lab.protocol2d import (N,iod,weighted_similarity,reference_metrics,conformal_quantile,
    grouped_folds,audit_splits,pixel_occluder,structured_point_dropout,TRAIN_SHAPES,HELDOUT_SHAPES,
    summarize,wilson,point_visibility,paired_improvement)

def face():
    rng=np.random.default_rng(2);p=rng.uniform(.15,.85,(N,2));p[33]=p[133]=[.35,.4];p[263]=p[362]=[.65,.4];return p

def test_procrustes_recovers_transform_without_reading_hidden():
    p=face();angle=.3;r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    target=p@(1.7*r)+[.2,-.3];v=np.arange(N)%3!=0;observed=target.copy();observed[~v]=np.nan
    fitted=weighted_similarity(p,observed,v.astype(float));np.testing.assert_allclose(fitted,target,atol=1e-12)
    observed[~v]=1e6;np.testing.assert_allclose(weighted_similarity(p,observed,v),fitted)

def test_shared_reference_normalization_and_partition_errors():
    p=face();q=p.copy();q[:100,0]+=.03;v=np.ones(N,bool);v[:100]=False
    score=reference_metrics(q,p,v)
    assert score['hidden_nme']==pytest.approx(.1);assert score['visible_nme']==0
    assert score['all_nme']==pytest.approx(.1*100/N)
    assert reference_metrics(q,p,np.ones(N,bool))['hidden_nme'] is None

def test_structured_dropout_count_and_variety():
    rng=np.random.default_rng(4);counts=[];families=set()
    for _ in range(300):
        keep,family,_=structured_point_dropout(face(),rng);counts.append((~keep).sum());families.add(family)
    assert min(counts)>=24 and max(counts)<=334 and max(counts)-min(counts)>250
    assert families=={'anatomical','blob','side','scattered'}

def test_mask_geometry_held_out_and_deterministic():
    assert not set(TRAIN_SHAPES)&set(HELDOUT_SHAPES)
    for shape in TRAIN_SHAPES+HELDOUT_SHAPES:
        a=pixel_occluder(face(),shape,'eyes',.4,np.random.default_rng(1))
        b=pixel_occluder(face(),shape,'eyes',.4,np.random.default_rng(1))
        np.testing.assert_array_equal(a,b);assert a.dtype==bool and a.shape==(128,128)
    with pytest.raises(ValueError):pixel_occluder(face(),'ellipse','nose',.8,np.random.default_rng(1))

def test_fold_groups_link_identity_session_and_duplicate_hash():
    r=[{'image_id':str(i),'source_photo_id':str(i)} for i in range(10)]
    r[0]['identity_id']=r[1]['identity_id']='personA';r[1]['session_id']=r[2]['session_id']='sessionA'
    r[3]['image_sha256']=r[4]['image_sha256']='duplicate'
    folds=grouped_folds(r,3);assert folds[0]==folds[1]==folds[2];assert folds[3]==folds[4]
    perm=np.array([9,3,2,7,0,8,1,6,5,4]);shuffled=grouped_folds([r[i] for i in perm],3)
    np.testing.assert_array_equal(shuffled,folds[perm])

def test_cross_split_identity_is_rejected_and_unknown_not_claimed():
    r=[{'image_id':'a','split':'train','source_photo_id':'1'}, {'image_id':'b','split':'test','source_photo_id':'2'}]
    assert not audit_splits(r)['identity_disjoint_verified']
    r[0]['identity_id']=r[1]['identity_id']='same'
    with pytest.raises(ValueError,match='identity_id'):audit_splits(r)

def test_conformal_finite_sample_rank_and_small_sample_abstention():
    assert conformal_quantile(np.arange(1,20),.1)==18
    with pytest.raises(ValueError,match='Too few'):conformal_quantile([1,2,3],.1)
    lo,hi=wilson(9,10);assert 0<lo<.9<hi<1;assert wilson(0,0) is None

def test_photo_cluster_summary_does_not_count_repeated_masks_as_independent_photos():
    rows=[{'method':'detector','condition':'half','photo_id':'a','all_nme':.1,'visible_nme':.1,'hidden_nme':None} for _ in range(10)]
    rows.append({'method':'detector','condition':'half','photo_id':'b','all_nme':.3,'visible_nme':.3,'hidden_nme':None})
    summary=summarize(rows,bootstrap=100)['detector']['half']
    assert summary['photos']==2 and summary['views']==11 and summary['all_nme']==pytest.approx(.2)
    assert summary['hidden_nme'] is None

def test_paired_improvement_matches_cases_and_counts_photos():
    rows=[]
    for i in range(5):
        for case in ['a','b']:
            for method,error in [('pipeline',.1),('oracle_aligned_mean',.2)]:
                rows.append({'method':method,'photo_id':str(i),'condition':case,'hidden_nme':error})
    result=paired_improvement(rows);assert result['photos']==5 and result['paired_views']==10
    assert result['improvement']==pytest.approx(.1) and result['clearly_better']
