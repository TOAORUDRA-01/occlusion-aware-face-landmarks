import numpy as np
import pytest
torch=pytest.importorskip('torch')
from face_lab.uncertain2d import (RefinedDetector,SoftCompletion,gaussian_nll,oracle_inputs,
    correlated_noise,soft_mean_fit,predict_detector_photo,SCHEMA)

def setup():
    torch.set_num_threads(2);torch.manual_seed(3)
    t=np.random.default_rng(5).uniform(.2,.8,(478,2)).astype('float32')
    basis=np.random.default_rng(1).normal(0,.001,(8,956)).astype('float32')
    return t,RefinedDetector(t.reshape(-1),basis),SoftCompletion(t)

def test_refinement_visibility_uncertainty_and_image_only_shapes():
    t,det,comp=setup();image=torch.randn(2,3,128,128)
    d=det(image);v=torch.sigmoid(d['logits']);c=comp(image,d['mean'],v,d['sigma'])
    assert d['mean'].shape==c['mean'].shape==(2,478,2);assert v.shape==(2,478)
    assert torch.all(d['sigma']>0) and torch.all(c['sigma']>0)
    loss=gaussian_nll(c['mean'],c['sigma'],torch.tensor(np.repeat(t[None],2,0)))
    loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in comp.parameters())

def test_oracle_never_reads_hidden_reference_coordinates():
    t,_,_=setup();v=np.arange(478)%2==0;a=t.copy();a[~v]=np.nan
    first=oracle_inputs(a,v,t);a[~v]=1000;second=oracle_inputs(a,v,t)
    for x,y in zip(first,second):np.testing.assert_array_equal(x,y)

def test_soft_procrustes_changes_continuously_with_probability():
    t,_,_=setup();p=torch.tensor(t[None]);p[:,0]+=.1;s=torch.full_like(p,.03)
    v=torch.ones(1,478);v[:,0]=.4999;a=soft_mean_fit(torch.tensor(t),p,v,s)
    v[:,0]=.5001;b=soft_mean_fit(torch.tensor(t),p,v,s)
    assert torch.max(torch.abs(a-b))<1e-4

def test_noise_is_correlated_and_reproducible():
    t,_,_=setup();a=correlated_noise(t,np.random.default_rng(3));b=correlated_noise(t,np.random.default_rng(3))
    np.testing.assert_array_equal(a,b);assert not np.allclose(a,t)

def test_gaussian_loss_has_finite_gradients_and_penalizes_excessive_sigma():
    target=torch.zeros(1,478,2);mean=torch.zeros_like(target,requires_grad=True)
    a=gaussian_nll(mean,torch.full_like(mean,.02),target);b=gaussian_nll(mean,torch.full_like(mean,.2),target)
    assert a<b;a.backward();assert torch.isfinite(mean.grad).all()

def test_detector_checkpoint_runs_without_completion_checkpoint(tmp_path):
    from PIL import Image
    t,det,_=setup()
    torch.save({'schema':SCHEMA+'-detector','mean':det.coarse.mean,'basis':det.coarse.basis,'state_dict':det.state_dict(),
                'calibration':{'temperature':1.,'detector_sigma_scale':1.}},tmp_path/'detector2d.pt')
    result=predict_detector_photo(tmp_path,Image.new('RGB',(256,128),'white'))
    assert result['mean'].shape==(478,2) and result['sigma'].shape==(478,2)
    assert np.isfinite(result['mean']).all() and (result['sigma']>0).all()
    assert 'lower90' not in result
