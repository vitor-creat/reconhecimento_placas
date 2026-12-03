import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
    
class DatasetDigits(Dataset):
    def __init__(self, imageList,transforms = None, str2cls = None):
        super().__init__()
        # print(len(imageList), type(imageList))
        self.transforms = transforms
        self.imageList = imageList
        if str2cls is not None:
            self.str2Class = str2cls
        else:
            self.str2Class = {'0':0,'1':1,'2':2,'3':3,'4':4,'5':5, '6':6,'7':7,'8':8,'9':9,'A':10,'B':11,'C':12,'D':13,'E':14,'F':15,'G':16,'H':17,'I':18,'J':19,'K':20,'L':21,'M':22,'N':23,'P':24,'Q':25,'R':26,'S':27,'T':28,'U':29,'V':30,'W':31,'X':32,'Y':33,'Z':'34'}
        
    
    def __getitem__(self, idx):
        imageName = self.imageList[idx][1]
        className = self.imageList[idx][0]
        label = self.str2Class[className]
        # print(imageName)
        # input()
        loadImage = Image.open(imageName).convert('RGB')
        npImage = np.array(loadImage)
        
        # npImage = npImage[...,0:3]
        if self.transforms:
            npImage = self.transforms(npImage)
        return npImage, label
    
    def __len__(self):
        return len(self.imageList)