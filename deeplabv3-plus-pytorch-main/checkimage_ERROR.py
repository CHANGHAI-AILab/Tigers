import os 
import glob
from PIL import Image
import numpy as np
from skimage import io,color
from skimage import io
"""
for each in glob.glob("/data/deeplabv3-plus-pytorch/xla_twoclass/Images/*"):
	try:
	    image = Image.open(each)
	    if len(np.shape(image)) == 3 and np.shape(image)[2] == 3:
	    	pass
	    else:
	        image = image.convert('RGB')
	        pass

	except Exception as e:
	 	print(each)

for each in glob.glob("/data/deeplabv3-plus-pytorch/xla_twoclass/Labels/*"):
	try:
	    image = Image.open(each)
	    if len(np.shape(image)) == 3 and np.shape(image)[2] == 3:
	    	pass
	    else:
	        image = image.convert('RGB')
	        pass

	except Exception as e:
	 	print(each)
"""
all1=[]
for path in glob.glob("/data/zwt/deeplabv3-plus-pytorch-main/normal_he/test_patch_predictions/25/*"):
    label = Image.open(path).convert("RGB")
    label = np.array(label)
    label = color.rgb2gray(label)
    image = (label*255.0).astype('uint8')
    for each in np.unique(image):
        if each not in all1:
            all1.append(each)
print('we have all color',all1)


