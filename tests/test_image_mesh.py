import numpy as np
import pytest
torch=pytest.importorskip('torch')
from PIL import Image
from face_lab.image_mesh import ImageMeshNet,letterbox,occlude,covered_points,predict_image,load_image_model,SCHEMA

def test_letterbox_preserves_aspect_and_inverse():
    im=Image.new('RGB',(240,120),'white');rgb,s,offset=letterbox(im)
    assert rgb.shape==(128,128,3);np.testing.assert_allclose(offset,[0,32])
    p=np.array([[10.,20.],[200.,100.]])
    np.testing.assert_allclose(((p*s+offset)-offset)/s,p)

def test_real_pixel_occlusion_and_hidden_membership():
    image=np.full((128,128,3),255,dtype='uint8');masked,cover=occlude(image,'left')
    assert np.all(masked[:,:64]==[45,50,57]);assert np.all(masked[:,64:]==255)
    np.testing.assert_array_equal(covered_points(np.array([[.1,.5],[.9,.5]]),cover),[True,False])

def test_rgb_only_prediction_and_pixel_sensitivity():
    torch.manual_seed(1);mean=np.full(956,.5,dtype='float32');basis=np.random.default_rng(1).normal(0,.01,(8,956)).astype('float32')
    model=ImageMeshNet(mean,basis).eval()
    with torch.no_grad():model.head.weight.normal_(0,.1)
    a=predict_image(model,Image.new('RGB',(240,120),'white'));b=predict_image(model,Image.new('RGB',(240,120),'black'))
    assert a.shape==(478,2) and np.isfinite(a).all();assert not np.allclose(a,b)

def test_image_checkpoint_roundtrip(tmp_path):
    m=ImageMeshNet(np.full(956,.5,dtype='float32'),np.zeros((8,956),dtype='float32'))
    torch.save({'schema':SCHEMA,'mean':m.mean,'basis':m.basis,'state_dict':m.state_dict()},tmp_path/'image_model.pt')
    restored=load_image_model(tmp_path);q=predict_image(restored,Image.new('RGB',(200,100),'white'))
    np.testing.assert_allclose(q,np.tile([100,50],(478,1)))
