import os
import torch
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from model import DigitModel, DigitModelV2
from dataset import DatasetDigits
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from sklearn.metrics import precision_recall_fscore_support
import numpy as np
import argparse
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import datetime
import sys
import pandas as pd
class Logger(object):
    def __init__(self, filename="default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a')

    def write(self, menssage):
        self.terminal.write(menssage)
        self.log.write(menssage)
        self.log.flush()

    def flush(self):
        pass

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", required=False, type=int, default=16, help='Number of epochs for training (default: 16)')
    parser.add_argument("--lr", type=float, default=0.001, help='Learning rate for training (default: 0.001)')
    parser.add_argument("--batch",type=int, default=16, help='Batch size for training (default: 16)')
    parser.add_argument("--fine_tuning", type=bool, default=False, help='Whether to perform fine-tuning on the model (default: False)')
    parser.add_argument("--model", type=str, default='', help="Identifies the model that will be used for fine-tuning.")
    parser.add_argument("--dataset-path", type=str, default="/media/vitor/Dados/CNN_letters_custom_kfold", help='Path to the dataset directory')
    parser.add_argument("--split-path", type=str, default='', required=True, help='Path to the split file (default: None)')
    parser.add_argument("--str2cls-path", type=str, default='', required=True, help='Path to the str2cls file (default: None)')
    parser.add_argument("--session", type=str, default='', help='Session name for logging (default: timestamp)')
    parser.add_argument("--device", type=str, default='cuda', help='Device to use for training (default: cuda)')
    parser.add_argument("--num-workers", type=int, default=4, help='Number of workers for data loading (default: 4)')
    args = parser.parse_args()

    if args.fine_tuning and not args.model:
        parser.error("The argument '--model' is required when the fine_tuning argument is used")


    
    #Parametros
    datasetPath = args.dataset_path
    epocas = args.epocas
    learning_rate = args.lr
    batch_size = args.batch
    fine_tuning = args.fine_tuning
    graphs_name = args.session
    minLoss = 5.0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    PATH_GRAFICOS = "grafico"

    if not os.path.exists(PATH_GRAFICOS):
        os.makedirs(os.path.join(PATH_GRAFICOS, "treino"), exist_ok=True)
        os.makedirs(os.path.join(PATH_GRAFICOS, "fine_tunning"), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_name = f"{args.session}_{timestamp}" if args.session else timestamp
    log_file = f"logs/{session_name}.log"

    sys.stdout = Logger(log_file, sys.stdout)
    sys.stderr = Logger(log_file, sys.stderr)
    print(f"Starting training session: {session_name}")
    print(f"Logging to: {log_file}")
    print('='* 50)

    files_pd_train = pd.read_csv(os.path.join(args.split_path, "train.csv"), dtype={"class_name": str})
    files_pd_val = pd.read_csv(os.path.join(args.split_path, "val.csv"), dtype={"class_name": str})
    str2cls_pd = pd.read_csv(args.str2cls_path, sep=":", header=None, dtype={0: str, 1: int})

    str2cls = {str(row[0]): int(row[1]) for row in str2cls_pd.values}
    digitsClass = str2cls_pd.values[:, 0]
    files_train = [
        (cls_name, os.path.join(datasetPath, rel_path))
        for cls_name, rel_path in zip(files_pd_train["class_name"], files_pd_train["filepath"])
    ]
    files_val = [
        (cls_name, os.path.join(datasetPath, rel_path))
        for cls_name, rel_path in zip(files_pd_val["class_name"], files_pd_val["filepath"])
    ]

    print(f'files_train: {len(files_train)}')
    print(f'files_val: {len(files_val)}')
    # input()


    if fine_tuning == False:

        transforms_val = v2.Compose([
        v2.ToImage(),
        v2.Resize((128,128)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        transforms_train = v2.Compose([
        v2.ToImage(),
        v2.Resize(size=(128, 128), antialias=True),
        v2.RandomRotation(degrees=8, fill=255),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.RandomAffine(
            degrees=0,
            translate=(0.04, 0.04),
            scale=(0.96, 1.04),
            fill=255,
        ),
        v2.RandomPerspective(distortion_scale=0.15, p=0.3, fill=255),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        datasetTrain = DatasetDigits(files_train, transforms_train, str2cls)
        datasetVal = DatasetDigits(files_val, transforms_val, str2cls)

        dataLoaderTrain = DataLoader(datasetTrain, batch_size, num_workers=args.num_workers, pin_memory=True, shuffle=True, drop_last=True)
        dataLoaderVal = DataLoader(datasetVal, 1, num_workers=args.num_workers, pin_memory=True, shuffle=False)

        Cnn = DigitModelV2(n_classes=len(str2cls))
        image, label = next(iter(dataLoaderTrain))

        Cnn = Cnn.to(device)
        criterio = CrossEntropyLoss().to(device)
        otimizador = SGD(Cnn.parameters(),learning_rate, momentum=0.9, weight_decay=1e-4)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(otimizador, step_size=max(1, args.epocas // 3), gamma=0.2)

        # escalador para o gradiente com precisão mista. Serve para diminuir a precisão, economizando memória. Permitindo batches maiores
        scaler = torch.amp.GradScaler("cuda")

        listLossTrain = []
        listLossVal = []
        listAccTrain = []
        listAccVal = []

        listPrecisionTrain = []
        listRecallTrain = []
        listFbetaTrain = []

        listPrecisionVal = []
        listRecallVal = []
        listFbetaVal = []
                
        metrics_history = []
        
        print(f"Treinamento iniciando com {len(files_train)} imagens de treino e {len(files_val)} imagens de validação.")
        print(f"Número de classes: {len(str2cls)}")
        print(f"Treinamento com {epocas} épocas.")
        
        for epoca in range(epocas):
            
            totalLossTrain = 0.0
            accuracyTotalTrain = 0.0
            totalLossVal = 0.0
            accuracyTotalVal = []

            labelTrain = []
            predTrain = []

            labelVal = []
            predVal = []


            
            Cnn.train(True)
            iteration = 0
            pbar = tqdm(dataLoaderTrain, desc=f"epoca {epoca}")
            for (image, label) in pbar:
                otimizador.zero_grad()
                image = image.to(device)
                label = label.to(device)
                inferencia = Cnn(image)
                loss = criterio(inferencia, label)
                loss_train = criterio(inferencia, label)
                scaler.scale(loss).backward()
                scaler.step(otimizador)
                scaler.update()
                totalLossTrain += loss
                predictions = torch.argmax(inferencia, dim=1)
                tensorComparacao = predictions == label

                labelTrain.extend(label.detach().cpu().numpy())
                predTrain.extend(predictions.detach().cpu().numpy())


                # print(f"predição: {predictions}, Gabarito: {label}, Tensor Resultante: {tensorComparacao}")
                # input()

                accuracy = tensorComparacao.float().mean()
                acc_train = tensorComparacao.float().mean()
                accuracyTotalTrain += accuracy
                
                iteration += 1
                pbar.set_postfix(loss = f"{loss.item():.4}", acc = accuracy.item())
            

            totalLossTrain /= len(dataLoaderTrain)

            accuracyTotalTrain /= len(dataLoaderTrain)

            precisionTrain, recallTrain, fbetaTrain, _ = precision_recall_fscore_support(labelTrain, predTrain, average='macro', zero_division=0)

            listLossTrain.append(totalLossTrain.item())
            listAccTrain.append(accuracyTotalTrain.item())

            listPrecisionTrain.append(precisionTrain)
            listRecallTrain.append(recallTrain)
            listFbetaTrain.append(fbetaTrain)

            Cnn.eval()
            with torch.no_grad():
                for iteration, (image, label) in enumerate(dataLoaderVal):

                    image = image.to(device)
                    label = label.to(device)

                    inferencia = Cnn(image)
                    loss = criterio(inferencia, label)
                    loss_val = criterio(inferencia, label)
                    totalLossVal += loss
                    predictions = torch.argmax(inferencia, dim=1)
                    tensorComparacao = predictions == label

                    labelVal.extend(label.detach().cpu().numpy())
                    predVal.extend(predictions.detach().cpu().numpy())
                    
                    # batch size de val e train são diferentes
                    # accuracy = torch.sum(tensorComparacao) / batch_size
                    accuracy = tensorComparacao.float().mean()
                    acc_val = tensorComparacao.float().mean()
                    accuracyTotalVal.append(accuracy.item()) 

            precisionVal, recallVal, fbetaVal, _ = precision_recall_fscore_support(labelVal, predVal, average='macro', zero_division=0)

            accuracyTotalVal = np.array(accuracyTotalVal).mean()
            totalLossVal = totalLossVal / len(dataLoaderVal)

            listAccVal.append(accuracyTotalVal)
            listLossVal.append(totalLossVal.item())

            listPrecisionVal.append(precisionVal)
            listRecallVal.append(recallVal)
            listFbetaVal.append(fbetaVal)

            metrics_history.append(
                {
                "epoca": epoca + 1,
                "accuracy_train":acc_train.item(),
                "loss_train":loss_train.item(),
                "precision_train": precisionTrain,
                "recall_train": recallTrain,
                "fbeta_train": fbetaTrain,

                "accuracy_train":acc_val.item(),
                "loss_train":loss_val.item(),
                "precision_val": precisionVal,
                "recall_val": recallVal,
                "fbeta_val": fbetaVal
                }
                )
            os.makedirs("metricas", exist_ok=True)
            pd.DataFrame(metrics_history).to_csv(f"metricas/csv/metricas_treinamento_{session_name}.csv", index=False)
            lr_scheduler.step()

            if minLoss > totalLossVal:
                minLoss = totalLossVal
                if not os.path.exists('best_model'):
                    os.makedirs('best_model')
                torch.save(Cnn.state_dict(), f'best_model/ModelDigit_{session_name}.pth')
                print(f"Melhor modelo encontrado!!!")
            print(f"acurácia validação: {accuracyTotalVal:.4f}, Perda Total na validação {totalLossVal.item():.4f}")
    
        x = range(epocas)
        x = list(x)
        y = list(listLossTrain)
        plt.plot(x, y)
        plt.title("Loss de treino")
        # plt.ylim(0,5)
        plt.savefig(os.path.join(PATH_GRAFICOS, "treino",  f"loss_de_treino_{graphs_name}.png"), dpi=300)
        plt.show()

        y_acc = list(listAccTrain)
        plt.plot(x,y_acc)
        plt.title("Acurácia de treino")
        
        plt.savefig(os.path.join(PATH_GRAFICOS, "treino", f"acc_de_treino_{graphs_name}.png"), dpi=300)
        plt.show()

        y_LossTrain = list(listLossVal)
        plt.plot(x,y_LossTrain)
        plt.title("loss na validação")
        # plt.ylim(0,5)
        plt.savefig(os.path.join(PATH_GRAFICOS, "treino", f"loss_de_val_{graphs_name}.png"), dpi=300)
        plt.show()

        y_accVal = list(listAccVal)
        plt.plot(x,y_accVal)
        plt.title("Acurácia na validação")
        plt.savefig(os.path.join(PATH_GRAFICOS, "treino", f"acc_de_val_{graphs_name}.png"), dpi=300)
        plt.show()
        print(listAccVal)

        with open(f'metricas/txts_metrics/loss_treino_{session_name}.txt', 'w') as file:
            for l in listLossTrain:
                file.writelines(str(l))

        with open(f'metricas/txts_metrics/acc_treino.txt_{session_name}.txt', 'w') as file:
            for l in listAccTrain:
                file.writelines(str(l))

        with open(f'metricas/txts_metrics/loss_val.txt_{session_name}.txt', 'w') as file:
            for l in listLossVal:
                file.writelines(str(l))

        with open(f'metricas/txts_metrics/acc_val.txt_{session_name}.txt', 'w') as file:
            for l in listAccVal:
                file.writelines(str(l))

    else:
        import torch.nn as nn

        LoadModel = DigitModel()
        LoadModel.load_state_dict(torch.load(f'best_model/ModelDigit_{session_name}.pth'))

        topclf = nn.Linear(128, len(str2cls))
        LoadModel.cls[4] = topclf

        LoadModel.to(device)
        criterio = CrossEntropyLoss().to(device)
        otimizador = SGD(LoadModel.parameters(),learning_rate, momentum=0.9, weight_decay=1e-4)

        transforms = v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(size=(128, 128), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        datasetTrain = DatasetDigits(files_train, transforms, str2cls)
        datasetVal = DatasetDigits(files_val, transforms, str2cls)

        dataLoaderTrain = DataLoader(datasetTrain, batch_size, True)
        dataLoaderVal = DataLoader(datasetVal, 1, False)

        print(f"Fine tuning iniciando com {len(files_train)} imagens de treino e {len(files_val)} imagens de validação.")
        print(f"Número de classes: {len(str2cls)}")
        print(f"Treinamento com {epocas} épocas.")


        for epoca in range(epocas):

            totalLossTrain = 0.0
            accuracyTotalTrain = 0.0
            totalLossVal = 0.0
            accuracyTotalVal = 0.0

            LoadModel.train(True)

            for iteration, (image, label) in enumerate(dataLoaderTrain):
                otimizador.zero_grad()
                image = image.to(device)
                label = label.to(device)
                inferencia = LoadModel(image)
                loss = criterio(inferencia, label)
                loss.backward()
                otimizador.step()
                totalLossTrain += loss
                
                if iteration % 100 == 0:
                    print(f"epoca {epoca}, iteração: {iteration}, perda {loss.item():.4f}")

            totalLossTrain /= len(dataLoaderTrain)
            accuracyTotalTrain /= len(dataLoaderTrain)

            listLossTrain.append(totalLossTrain.item())
            listAccTrain.append(accuracyTotalTrain.item())
            # print(f"a perda por epoca no treino é: {totalLoss}")


            LoadModel.eval()
            with torch.no_grad():
                for iteration, (image, label) in enumerate(dataLoaderVal):

                    image = image.to(device)
                    label = label.to(device)
                    inferencia = LoadModel(image)
                    loss = criterio(inferencia, label)
                    totalLossVal += loss
                    predictions = torch.argmax(inferencia, dim=1)
                    tensorComparacao = predictions == label
                    accuracy = torch.sum(tensorComparacao)
                    accuracyTotal += accuracy
                    # if iteration % 100 == 0:
                    #     print(loss.item())
            accuracyTotalVal = accuracyTotalVal/ len(dataLoaderVal)
            totalLossVal = totalLossVal / len(dataLoaderVal)

            listAccVal.append(accuracyTotal.item())
            listLossVal.append(totalLossVal.item())

            if minLoss > totalLossVal:
                minLoss = totalLossVal
                torch.save(LoadModel.state_dict(), 'best_model/ModelDigit.pth')
                print(f"Melhor modelo encontrado!!!")
            print(f"acurácia validação: {accuracyTotalTrain.item():.4f}, Perda Total na validação {totalLossVal.item():.4f}")
            #print(f"Fim da epoca {epoca}")
            x = range(epocas)
            x = list(x)
            y = list(listLossTrain)
            plt.plot(x, y)
            plt.title("Loss de treino pós ajuste fino")
            # plt.ylim(0,5)
            plt.savefig(os.path.join(PATH_GRAFICOS, "fine_tunning", "loss_de_treino_fineTunning.png"), dpi=300)
            plt.show()

            y_acc = list(listAccTrain)
            plt.plot(x,y_acc)
            plt.title("Acurácia de treino")
            plt.savefig(os.path.join(PATH_GRAFICOS, "fine_tunning", "acc_de_treino_fineTunning"), dpi=300)
            plt.show()
            y_LossTrain = list(listLossVal)
            plt.plot(x,y_LossTrain)
            plt.title("loss na validação")
            # plt.ylim(0,5)
            plt.savefig(os.path.join(PATH_GRAFICOS, "fine_tunning", "loss_de_val_fineTunning"), dpi=300)
            plt.show()
            y_accVal = list(listAccVal)
            plt.plot(x,y_accVal)
            plt.title("Acurácia na validação")
            plt.savefig(os.path.join(PATH_GRAFICOS, "fine_tunning", "acc_de_val_fineTunning"), dpi=300)
            plt.show()


            
            
if __name__ == "__main__":
    main()