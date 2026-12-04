#!/bin/bash


conda activate reconhecimento_placa

    python mainDigit.py \
        --epocas 30 \
        --lr 0.0001 \
        --batch 16 \
        --split-path "/media/vitor/Dados/CNN_letters_custom_kfold/fold_0" \
        --str2cls-path "/media/vitor/Dados/CNN_letters_custom_kfold/str2cls.txt" \
        --session "kfold_0" \
        --dataset-path "/media/vitor/Dados/CNN_letters_custom"