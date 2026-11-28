import numpy as np
import pytest
torch=pytest.importorskip('torch')
from face_lab.rotation_detector import FaceLocalizer,CropLandmarker,crop_images,points_to_crop,points_from_crop,covariance_to_frame,forward_detector

def test_tensor_crop_roundtrip_and_covariance_rotation():
    torch.set_num_threads(2);p=torch.rand(2,478,2);roi=torch.tensor([[.4,.6,.7,.5],[.5,.5,.9,-.7]])
    torch.testing.assert_close(points_from_crop(points_to_crop(p,roi),roi),p,atol=1e-6,rtol=1e-5)
    cov=covariance_to_frame(torch.full_like(p,.1),roi);assert cov.shape==(2,478,2,2)
    assert torch.linalg.eigvalsh(cov).min()>0

def test_full_rgb_detector_shapes_and_gradients():
    torch.set_num_threads(2);torch.manual_seed(1);mean=np.random.default_rng(1).uniform(.2,.8,956).astype('float32');basis=np.random.default_rng(2).normal(0,.002,(8,956)).astype('float32')
    loc=FaceLocalizer();lm=CropLandmarker(mean,basis);im=torch.randn(2,3,256,256)
    out=forward_detector(loc,lm,im);assert out['mean'].shape==(2,478,2) and out['sigma'].min()>0
    out['mean'].square().mean().backward();assert any(p.grad is not None for p in lm.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(loc.parameters())+list(lm.parameters()))

def test_torch_crop_follows_predicted_rotation_without_labels():
    image=torch.zeros(1,3,256,256);image[:,:,123:134,187:198]=1;roi=torch.tensor([[.5,.5,1.,np.pi/2]])
    crop=crop_images(image,roi);position=torch.nonzero(crop[0,0]>.8).float().mean(0)
    torch.testing.assert_close(position,torch.tensor([64.,128.]),atol=2,rtol=0)
