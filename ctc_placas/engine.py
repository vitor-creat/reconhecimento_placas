import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import collections
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import sys
import datetime
import jiwer
from utils import save_model, Logger

class Engine:
    def __init__(self, model, optimizer, criterion, epochs=8, early_stop=False, device='cpu', mapping_inv=None, experiment_name=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.epochs = epochs
        self.early_stop = early_stop
        self.device = device
        self.mapping_inv = mapping_inv
        self.val_vis = 'saved_images'
        self.experiment_name = experiment_name
        self.metrics_history = []
        if not os.path.exists(self.val_vis):
            os.makedirs(self.val_vis)

    def _decode_ctc(self, out, target):
        preds = out.permute(1, 0, 2).argmax(dim=2)
        max_len = target.size(1)
        decoded_preds = torch.zeros((preds.size(0), max_len), dtype=target.dtype, device=self.device)

        for i, p in enumerate(preds):
            p = torch.unique_consecutive(p)
            p = p[p > 0] 
            length = min(len(p), max_len)
            decoded_preds[i, :length] = p[:length]

        return decoded_preds

    def fit(self, dataloader, val_dataloader):
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        session_name = f"{self.experiment_name}_{timestamp}" if self.experiment_name else timestamp
        log_file = f"logs/{self.experiment_name}.log"
    
        sys.stdout = Logger(log_file, sys.stdout)
        sys.stderr = Logger(log_file, sys.stderr)
        print(f"Starting training session: {session_name}")
        print(f"Logging to: {log_file}")
        print('='* 50)
        hist_loss = []
        preds_train = []
        labels_train = []

        preds_val = []
        labels_val = []
        for epoch in range(self.epochs):
            self.model.train()
            tk = tqdm(dataloader, total=len(dataloader))
            loss_epoch = []
            acc_epoch = []
            for data, target in tk:
                data = data.to(device=self.device)
                target = target.to(device=self.device)
                self.optimizer.zero_grad()

                out, loss = self.model(data, target, criterion=self.criterion)

                loss_epoch.append(loss.item())

                loss.backward()

                self.optimizer.step()

                self.prediction = self._decode_ctc(out, target)
                '''                
                print("out:", out.shape)                      # esperado (T, N, C)
                print("target:", type(target), target.shape, target.dtype)
                print("pred:", type(self.prediction))
                if hasattr(self.prediction, "shape"):
                    print("pred shape:", self.prediction.shape, self.prediction.dtype)

                # olhe exemplos reais, não só shapes
                print("target:", target)
                print("pred:", self.prediction)
                input()
                '''
                acc = torch.sum(self.prediction == target) / target.numel()
                acc_epoch.append(acc.item())

                target = [' '.join(str(x) for x in row) for row in target.detach().cpu().tolist()]
                self.prediction = [' '.join(str(x) for x in row) for row in self.prediction.detach().cpu().tolist()]
                output_train = jiwer.process_words(target, self.prediction)
                labels_train.extend(target)
                preds_train.extend(self.prediction)

                tk.set_postfix({'Epoch': epoch + 1, 'Loss': loss.item(), 'acc': acc.item()})

            totalLosstrain = np.array(loss_epoch).mean()
            accuracyTotalTrain = np.array(acc_epoch).mean()
            print(f'epoch loss: {totalLosstrain:.4f} | epoch acc: {accuracyTotalTrain:.4f}')
            # acurácia dos hits. 112 é o total de elementos dentro da lista
            accHits_train = output_train.hits / 112
            # calcula as metricas de precisão, recall e f1 score no treino
            precision_train = output_train.hits / (output_train.hits + (output_train.substitutions + output_train.insertions))
            recall_train = output_train.hits / (output_train.hits + output_train.substitutions + output_train.deletions)
            # print(f"hits: {output_train.hits}, substituições: {output_train.substitutions}, insersões: {output_train.insertions}")
            print(f"Precisão do treinamento: {precision_train}")
            print(f"Recall do treinamento: {recall_train}")
            print(f"Acurácia de Hits no treinamento: {accHits_train}")
            if precision_train + recall_train == 0.0:
                f1_score_train = 0.0
            else:
                f1_score_train = precision_train * recall_train / (precision_train + recall_train)

            totalLossVal = 0.0
            totalAccVal = 0.0
            best_loss = float('inf')

            self.model.eval()
            pbar = tqdm(val_dataloader, total=len(val_dataloader))
            with torch.no_grad():
                for (image, label) in pbar:
                    image = image.to(self.device)
                    label = label.to(self.device)
                    
                    outputs, loss_val = self.model(image, label, criterion=self.criterion)
                    
                    totalLossVal += loss_val.item()
                    predictions = self._decode_ctc(outputs, label)
                    predictions_val = self._decode_ctc(outputs, label)

                    
                    accuracy = torch.sum(predictions_val == label) / label.numel()
                    totalAccVal += accuracy.item()
                    label = [' '.join(str(x) for x in row) for row in label.detach().cpu().tolist()]
                    predictions_val = [' '.join(str(x) for x in row) for row in predictions_val.detach().cpu().tolist()]
                    output_val = jiwer.process_words(label, predictions_val)
                    labels_val.extend(label)
                    preds_val.extend(predictions_val)
                    pbar.set_postfix(loss=f"{loss.item():.4f}", acc=accuracy.item())
            accHits_val = output_val.hits / 112
            # calcula as metricas de precisão, recall e f1 score na validação
            precision_val = output_val.hits / (output_val.hits + (output_val.substitutions + output_val.insertions))
            recall_val = output_val.hits / (output_val.hits + output_val.substitutions + output_val.deletions)
            print(f"Precisão da validação: {precision_train}")
            print(f"Recall do validação: {recall_train}")
            if precision_val + recall_val == 0.0:
                f1_score_val = 0.0
            else:
                f1_score_val = precision_val * recall_val / (precision_val + recall_val)

            self.metrics_history.append({
                "epoch": epoch + 1, 
                "acc_train": acc.item(),
                "loss_train": loss.item(),
                "precision_train": precision_train,
                "recall_train": recall_train,
                "f1-Score_train": f1_score_train,

                "acc_val": accuracy.item(),
                "loss_val": loss_val.item(),
                "precision_val": precision_val,
                "recall_val": recall_val,
                "f1-Score_val": f1_score_val,                
            })
            os.makedirs("metrics", exist_ok=True)
            pd.DataFrame(self.metrics_history).to_csv(f"metrics/metricas_treinamento_{session_name}.csv", index=False)
            # print(type(precision_val))
            self.visualize_sample(image[0], predictions[0], epoch)
            totalLossVal /= len(val_dataloader)
            totalAccVal /= len(val_dataloader)
            
            if totalLossVal < best_loss:
                best_loss = totalLossVal
                save_model(self.model, f"{self.experiment_name}/models", f"best_model.pth")
                print('Novo melhor modelo encontrado. Modelo salvo!')
            
            print(f"Epoch {epoch + 1}: Loss train: {totalLosstrain:.4f}, Acc train: {accuracyTotalTrain:.4f}, Loss val: {totalLossVal:.4f}, Acc val: {totalAccVal:.4f}")



    def visualize_sample(self, tensor, pred, epoch):
        image = T.ToPILImage()(tensor[0].cpu())
        # print(type(pred[pred > 0]))
        # print(pred[pred > 0])
        # input()
        pred = pred[pred > 0]
        
        pred_name = ''.join([self.mapping_inv[int(i)] for i in pred.cpu().numpy()])
        image.save(os.path.join(self.val_vis, f'epoch_{epoch}_{pred_name}.png'))

    def evaluate(self, dataloader):
        self.model.eval()
        loss = 0
        hist_loss = []
        outs = collections.defaultdict(list)
        tk = tqdm(dataloader, total=len(dataloader))
        with torch.no_grad():
            for data, target in tk:
                data = data.to(device=self.device)
                target = target.to(device=self.device)

                out, loss = self.model(data, target, criterion=self.criterion)

                outs['pred'].append(out)
                outs['target'].append(target)


                hist_loss.append(loss)

                tk.set_postfix({'Loss':loss.item()})

        return outs, hist_loss

    def predict(self, image):
        image = Image.open(image).convert('L')
        transform_val = T.Compose([
            T.Resize((64, 256)),
            T.ToTensor()
        ])
        image_tensor = transform_val(image)
        image_tensor = image_tensor.unsqueeze(0)
        out, _ = self.model(image_tensor.to(device=self.device))
        out = out.permute(1, 0, 2)
        out = out.log_softmax(2)
        out = out.argmax(2)
        out = out.cpu().detach().numpy()

        return out




