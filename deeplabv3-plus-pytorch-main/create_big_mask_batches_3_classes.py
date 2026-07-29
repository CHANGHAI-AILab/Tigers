import os

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = pow(2,40).__str__()

import numpy as np 
import openslide
from PIL import Image
import glob
from skimage import io,color
from skimage import io
from skimage.transform import rescale, resize
"""
data = np.ones((9,9))
print(data)
print(data.shape)
x=2
y=4
data.fill(255)
print(data)
data[x:x+2,y:y+2]=data1
print(data)
"""
import sys
Image.MAX_IMAGE_PIXELS=None

import tifffile
def create_each_big_mask(image_name, prediction_masks_path, big_mask_path_name):
    d1,d2=0,0
    magnification = 0
    with tifffile.TiffFile(image_name) as f: 
        for tag in f.pages[0].tags.values():
            name,value = tag.name,tag.value
            if "ImageWidth" in name:
                print(value)
                d1=value
            if "ImageLength" in name:
                print(value)
                d2=value
            if "65421" in name:
                print(value)
                magnification = value

    print(d1,d2,magnification)
    downsample = int(80/magnification)
    data = np.ones((int(d2/downsample),int(d1/downsample)))
    print(data.shape)
    
    


    for path in glob.glob(prediction_masks_path+'/*', recursive=True):
        #print(path)

        try:

            label = Image.open(path).convert("RGB")
            label = np.array(label)
            label = color.rgb2gray(label)
            image = (label*255.0).astype('uint8')
            print(np.unique(image))
            image[image==0]=0
            image[image==27]=0
            image[image==91]=1

            """
            image = io.imread(path)
            print(np.unique(image))

            RGBnp = np.uint8(image)
            RGBnp[RGBnp == 255] = 1
            image = RGBnp[:,:,1]
            #image   = BinaryNP.fromarray(BinaryNP)
            #image = resize(image, (512,512))
            """
            
            image_name = path.split('/')[-1]
            image_name = image_name.replace('x=',' ')
            image_name = image_name.replace('y=',' ')
            image_name = image_name.replace('w=',' ')
            image_name = image_name.replace('h=',' ')
            x = int(image_name.split(',')[1].strip())
            y = int(image_name.split(',')[2].strip())
            h = int(image_name.split(',')[3].strip())
            data[int(y/downsample):int(y/downsample)+512,int(x/downsample):int(x/downsample)+512]=image
        except Exception as e:
            print(path)
            print(e)
            image = io.imread(path)
            #image = resize(image, (512,512))
            image_name = path.split('/')[-1]
            image_name = image_name.replace('x=',' ')
            image_name = image_name.replace('y=',' ')
            image_name = image_name.replace('w=',' ')
            image_name = image_name.replace('h=',' ')
            x = int(image_name.split(',')[1].strip())
            y = int(image_name.split(',')[2].strip())
            h = int(image_name.split(',')[3].strip())
            print(int(y/downsample),int(y/downsample)+512,int(x/downsample),int(x/downsample)+512)

    data[data==1]=0
    data[data!=0]=1

    #data[data!=0]=1
    data = data.astype(np.uint8)
    tifffile.imwrite(big_mask_path_name+'.tiff',data)

    data[data==1]=255
    data = resize(data, (int(data.shape[0]/10),int(data.shape[1]/10)))
    io.imsave(big_mask_path_name+'.jpg',data)


origin_path = sys.argv[1]+'/' # where orgin big images saved e.g. /data/zwt/deeplabv3-plus-pytorch-main/changxinghigh/test_20x/
prediction_patch_masks_path = sys.argv[2]+'/' # where patch predictions saved e.g. /data/zwt/deeplabv3-plus-pytorch-main/changxinghigh_predictions/

bigimages = os.listdir(origin_path)
for bigimg in bigimages:    # each folder of each big image
    print(bigimg)
    bigimg_name =bigimg.split('.')[0]
    image_name_path = origin_path + bigimg + '/'
    big_mask_path_name = prediction_patch_masks_path + bigimg_name + "_predictions"
    prediction_masks_path = prediction_patch_masks_path + bigimg_name + '/'
    create_each_big_mask(image_name_path, prediction_masks_path, big_mask_path_name)
