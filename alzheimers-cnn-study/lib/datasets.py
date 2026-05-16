import numpy as np
from PIL import Image
from PIL import ImageFile
import torch.utils.data as data
import random
from numpy import random as nprandom
import numpy as np
import pandas as pd
import random
import nibabel as nib
import scipy
from sklearn import preprocessing
from scipy.ndimage.interpolation import *
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch.nn.functional as F

class ADNI_dataset(data.Dataset):
   
    def __init__(self, method, data_lookup_file, mode = 'Train', n_label = 2):

        """The constructor method for the ADNI_dataset class. It takes 4 arguments:

        method: A string indicating the type of data to load (not defined in this code snippet).
        data_lookup_file: A string containing the path to a CSV file containing metadata about the data (such as filenames and labels).
        mode: A string indicating whether to load the dataset for training, validation, or testing. The default value is 'Train'.
        n_label: An integer indicating the number of labels in the data. The default value is 2.
        """

        # create a new instance of the LabelEncoder to encode the labels in the data_lookup_file as integers
        self.LABEL_MAPPING = preprocessing.LabelEncoder()
        
        # fit the encoder to the string labels
        if n_label == 3:
            self.LABEL_MAPPING.fit(["CN", "MCI", "AD"])
        elif n_label == 2:
            self.LABEL_MAPPING.fit(["CN", "AD"])
        
        # load csv into a dataframe to hold subject ID's and their corresponding labels
        self.MAPPING = pd.read_csv(data_lookup_file, sep='\t')
        
        self.method = method
        self.mode = mode
        
    def __len__(self):
        return self.MAPPING.shape[0]

    def __getitem__(self, idx):
        label = self.LABEL_MAPPING.transform([self.MAPPING.iloc[idx][3]])[0]
        try:
            MRI_path = self.MAPPING.iloc[idx][4]
            image = self.load_MRI(MRI_path) 
            image[np.isnan(image)] = 0.0
            # apply min-max normalisation
            image = (image - image.min())/(image.max() - image.min() + 1e-6)
            if self.method == "liu":
                return self.preprocess_Liu(image, 0, label) 
            
        except Exception as e:
            print(f"Failed to load #{idx}: {MRI_path}")
            print(f"Errors encountered: {e}")


    def load_MRI(self, image_path):
        return nib.load(image_path).get_fdata().squeeze()

    def preprocess_Liu(self, image, age, label):
        if self.mode == 'Train':
            image = self.augment_image(image)
            # input image size
            image = self.randomCrop(image,96,96,96)
        else:
            # input image size
            image = self.centerCrop(image,96,96,96)
        image = np.expand_dims(image,axis=0)
        return image.astype(np.float32), label

    def centerCrop(self, img, length, width, height):
        x = img.shape[0]//2 - length//2
        y = img.shape[1]//2 - width//2
        z = img.shape[2]//2 - height//2
        return img[x:x+length, y:y+width, z:z+height]

    def randomCrop(self, img, length, width, height):
        x = random.randint(0, img.shape[0] - length)
        y = random.randint(0, img.shape[1] - width)
        z = random.randint(0, img.shape[2] - height )
        return img[x:x+length, y:y+width, z:z+height]

    def augment_image(self, image):
        sigma = np.random.uniform(0.0,1.0,1)[0]
        return scipy.ndimage.filters.gaussian_filter(image, sigma, truncate=8)
