import numpy as np
from PIL import Image
from face_lab.rotation_geometry import reference_roi,to_crop,from_crop,rotation,rotate_view,letterbox256

def points():
    p=np.random.default_rng(4).uniform(.25,.75,(478,2));p[33]=p[133]=[.35,.42];p[263]=p[362]=[.65,.42];return p

def test_crop_mapping_roundtrip_and_roll_equivariance():
    p=points();roi=reference_roi(p);np.testing.assert_allclose(from_crop(to_crop(p,roi),roi),p,atol=1e-7)
    angle=35;r=rotation(angle);turned=(p-.5)@r.T+.5;roi2=reference_roi(turned)
    np.testing.assert_allclose(roi2[:2],(roi[:2]-.5)@r.T+.5,atol=1e-6);np.testing.assert_allclose(roi2[2],roi[2],atol=1e-6)
    np.testing.assert_allclose(to_crop(turned,roi2),to_crop(p,roi),atol=1e-6)

def test_image_rotation_moves_pixels_with_the_coordinates():
    image=np.zeros((256,256,3),dtype='uint8');image[123:134,187:198]=255
    marker=np.array([[192/256,128/256]],dtype='float32');out,p,_=rotate_view(image,marker,90)
    np.testing.assert_allclose(p,[[.5,.75]],atol=1e-7);xy=np.argwhere(out[...,0]>200).mean(0)
    np.testing.assert_allclose(xy,p[0,::-1]*256,atol=2)

def test_letterbox_uniform_geometry_and_mask_rotation():
    a,s,o=letterbox256(Image.new('RGB',(400,200),'white'));assert a.shape==(256,256,3);assert s==.64;np.testing.assert_allclose(o,[0,64])
    cover=np.zeros((256,256),bool);cover[:,128:]=True;_,p,c=rotate_view(a,points(),90,cover)
    assert c[192,128] and not c[64,128]
