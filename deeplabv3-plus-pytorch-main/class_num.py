from skimage import io,color
import numpy as np
from PIL import Image
import os
import sys

root = sys.argv[1]
label_path = [os.path.join(root, i, 'Images') for i in os.listdir(root)]
for each_label_path in label_path:
    each_label_path_list = [os.path.join(each_label_path, i) for i in os.listdir(each_label_path)]
    for each_label in each_label_path_list:
        print(each_label)
        label = Image.open(each_label).convert("RGB")
        label = np.array(label)
        label = color.rgb2gray(label)
        label = (label*255.0).astype('uint8')
        tar1 = np.unique(label)
        print(tar1)