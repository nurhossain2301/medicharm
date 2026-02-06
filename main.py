import numpy as np
import os
from utils import read_yaml, munchify_dict, Preprocess4Normalization, Preprocess4Normalization_v2
from dataloader import IMUDataset
from model import TSMambaIMU

import datetime
from train import Trainer
import argparse
import torch
seed = 0
np.random.seed(seed)

from torch.utils.data import DataLoader

from collections import Counter

def get_class_counts(dataset):
    labels = [dataset[i][1].item() for i in range(len(dataset))]
    return Counter(labels)
def compute_alpha(dataset, num_classes):
    counts = get_class_counts(dataset)
    alpha = torch.zeros(num_classes)

    for c in counts:
        alpha[c] = 1.0 / counts[c]

    alpha = alpha / alpha.sum()   # normalize
    return alpha

def main():
    parser = argparse.ArgumentParser(description="meditite model training")

    parser.add_argument("--learning_rate", type=str, required=True, help="learning_rate")
    parser.add_argument("--batch_size", type=str, required=True, help="batch_size")
    # parser.add_argument("--label_type", type=str, required=True, help="label_type")
    args = parser.parse_args()
    config = read_yaml("respiration/model_using_postcce/sbir.yaml")
    config = munchify_dict(config)
    pipeline=[Preprocess4Normalization_v2(config)]
    config['lr'] = args.learning_rate
    config['batch_size'] = args.batch_size

    train_dataset = IMUDataset(root_dir="respiration/model_using_postcce/npy_data/special_chunking", split="train", transform=pipeline)
    test_dataset  = IMUDataset(root_dir="respiration/model_using_postcce/npy_data/special_chunking", split="test", transform=pipeline)

    
    alpha = compute_alpha(train_dataset, num_classes=3).to('cuda')
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config.batch_size),
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config.batch_size),
        shuffle=False,
    )

    
    model = TSMambaIMU()
    
    best_score = 1e-8
    epochs = 200
    lr=float(config.lr)
    batch_size=int(config.batch_size)
    model_name = config.training.model_name + '_' + 'lr_'+str(lr)+ '_'+'batch_'+str(batch_size)+'_'+ str(config.data.label_category)+ '_' + str(config.model.num_classes)+ '_12_16.pt'
    trainer = Trainer(
        config = config,
        trainloader=train_loader,
        model = model,
        model_name=model_name,
        valloader = test_loader,
        batch_size=batch_size,
        epochs=epochs,
        lr = lr,
        alpha=alpha,
        best_score=best_score
    )
    trainer.train()
    best_score = trainer.best_f1score

if __name__ == "__main__":
    main()

