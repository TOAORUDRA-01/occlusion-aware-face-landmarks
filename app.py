"""Image-only 2D detector demo. No reference coordinates or completion weights."""
from pathlib import Path
import io
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import streamlit as st
from face_lab.rotation_detector import predict_image

st.title('2D facial landmark estimates')
st.caption('478 projected points; uncertain hidden positions are estimates. Research demonstration.')
folder=st.text_input('Trained model folder', 'models/rotation256')
photo=st.file_uploader('Choose a permitted face photo',type=['jpg','jpeg','png'])
st.write('The image model locates the face and estimates its in-plane tilt. Side views and natural occlusion remain difficult.')
if photo and st.button('Estimate landmarks'):
    if not (Path(folder)/'rotation_detector.pt').exists():
        st.error('Place the trained rotation_detector.pt in the model folder first.')
    else:
        image=ImageOps.exif_transpose(Image.open(photo)).convert('RGB')
        result=predict_image(folder,image)
        fig,ax=plt.subplots(figsize=(7,7));ax.imshow(image)
        p=result['mean'];ax.scatter(p[:,0],p[:,1],s=3,c='orange');ax.axis('off');st.pyplot(fig);plt.close(fig)
        st.caption(result['calibration_scope'])
        st.write('Average predicted positional sigma (pixels):',round(float(result['sigma'].mean()),2))
        data=io.BytesIO();np.savez_compressed(data,**result)
        st.download_button('Download 2D estimates and uncertainty',data.getvalue(),'prediction.npz')
