import os
import glob
import pandas as pd
import string
import collections

from tqdm import tqdm

import datetime

from PIL import Image

from sklearn.model_selection import train_test_split
from ultralytics import YOLO
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.v2 as T2
from torch.utils.data import DataLoader
import torch.optim as optim

from dataset import PlacaDataset
from engine import Engine
from model import CRNN
import argparse


parser = argparse.ArgumentParser(description='Treinar modelo CTC para reconhecimento de placas')
parser.add_argument('--epochs', type=int, default=16, help='Número de épocas')
parser.add_argument('--batch-size', type=int, default=16, help='Tamanho do batch')
parser.add_argument('--learning-rate', type=float, default=1e-4, help='Taxa de aprendizado')
parser.add_argument('--data-path', type=str, default='/media/vitor/Dados/datasets-plate-vision/dataset_placas_kfold', help='Caminho para os dados')
parser.add_argument("--split-path", type=str, default='', required=True, help='Path to the split file (default: None)')
parser.add_argument('--yolo-weights', type=str, default='best.pt', help='Caminho para os pesos do modelo YOLO')
parser.add_argument('--experiment-name', type=str, default='results', help='Nome do experimento')


args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


epochs = args.epochs
batch_size = args.batch_size
learning_rate = args.learning_rate
data_path = args.data_path
yolo_weights = args.yolo_weights
split_path = args.split_path

path = data_path

os.makedirs(f'{args.experiment_name}/models', exist_ok=True)
timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
session_name = f"{timestamp}"
log_file = f"{args.experiment_name}/{session_name}.log"

detect_model = YOLO(Path(yolo_weights))

# detect_model = YOLO(Path(".", "ctc_placas",'detection', 'best.pt'))


# print(data[20:30])
# print(dataTxt[20:30])
# input()

def process_dataframe(df):
    datas = collections.defaultdict(list)

    for _, row in df.iterrows():

        image_name = row['filepath']

        plate = Path(image_name).stem.upper()

        if len(plate) != 7:
            print(f"Ignorando imagem: {image_name}")
            continue

        datas['image'].append(image_name)
        datas['label'].append([mapping[c] for c in plate])

    return pd.DataFrame(datas)

files_pd_train = pd.read_csv(os.path.join(args.split_path, "train.csv"))
files_pd_val = pd.read_csv(os.path.join(args.split_path, "val.csv"))

all_letters = string.ascii_uppercase + string.digits

mapping = {}
mapping_inv = {}
i = 1
for x in all_letters:
    mapping[x] = i
    mapping_inv[i] = x
    i += 1

num_class = len(mapping) + 1

df_train = process_dataframe(files_pd_train)
df_val = process_dataframe(files_pd_val)
# print(df.head())

df_train.reset_index(drop=True, inplace=True)
df_val.reset_index(drop=True, inplace=True)

print(f'files_train: {len(df_train)}')
print(f'files_val: {len(df_val)}')
# input()

transform_train = T2.Compose([
    T2.Resize((64, 256)),
    T2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    T2.GaussianBlur(kernel_size=3, sigma=1),
    T2.RandomPerspective(distortion_scale=0.2, p=0.5),
    T2.ToTensor()
])

transform_val = T2.Compose([
    T2.Resize((64, 256)),
    T2.ToTensor()
])

train_data = PlacaDataset(path, df_train, detect_model,transform_train)
test_data = PlacaDataset(path, df_val, detect_model,transform_val)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
test_loader = DataLoader(test_data, batch_size=1, num_workers=0, pin_memory=True)



model = CRNN(in_channels=1, output=num_class).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CTCLoss()

engine = Engine(model, optimizer, criterion,device=DEVICE, epochs=epochs, mapping_inv=mapping_inv, experiment_name=args.experiment_name)
engine.fit(train_loader, test_loader)