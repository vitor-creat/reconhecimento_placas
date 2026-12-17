#!/bin/bash


conda activate reconhecimento_placa

    python kfoldTrain.py \
        --epochs 30 \
        --learning-rate 0.001 \
        --batch-size 16 \
        --data-path "/media/vitor/Dados/datasets-plate-vision/dataset_placas" \
        --split-path "/media/vitor/Dados/datasets-plate-vision/dataset_placas_kfold/fold_4" \
        --yolo-weights "/home/vitor/Documentos/reconhecimento_placas/ctc_placas/detection/best.pt" \
        --experiment-name "kfold_4_ctc_model_manual_dataset"