from torch.utils.tensorboard import SummaryWriter
from torch import optim
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score

import os
import torch
import datetime
from tqdm import tqdm
torch.manual_seed(0)

writer = SummaryWriter()

import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits,
            targets,
            reduction='none'
        )
        pt = torch.exp(-ce)

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * (1 - pt) ** self.gamma * ce
        else:
            loss = (1 - pt) ** self.gamma * ce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class Trainer:
    def __init__(
            self,
            config,
            trainloader,
            valloader,
            model,
            model_name,
            alpha,
            batch_size = 16,
            best_score = 1e-8,
            epochs = 25,
            lr = 0.0001
    ):
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.alpha=alpha
        # self.l1_lambda = l1_lambda
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.best_val_epoch = None
        self.best_val_loss = 1e8
        self.best_f1score = best_score
        self.save_dir = config.training.save_dir
        self.train_acc = []
        self.test_acc = []

        self.model_name = model_name
        self.trainloader = trainloader

        self.valloader = valloader
        self.model = model.to(self.device)
        self.gamma = 0.7


    def train(self):
        # criterion = nn.CrossEntropyLoss()
        criterion = FocalLoss(alpha=self.alpha, gamma=2.0)
    
      
    
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        # sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.85, patience=2, verbose=True)
        # sched = torch.optim.lr_scheduler.MultiStepLR(optimizer, gamma=0.5, milestones=[5,20])
        # sched = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=1e-8, max_lr = self.lr)

    
        # sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=20)

        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0
            count = 0
            progress_bar = tqdm(self.trainloader)
            progress_bar.set_description(f'Epoch: {epoch + 1}')
            train_y = []
            pred_train_y = []
            for x, y in progress_bar:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                y_pred = self.model(x)

#                 y = torch.unsqueeze(y, 1)
                # print(y.shape)
                loss = criterion(y_pred, y)
                loss.backward()
                optimizer.step()
                # sched.step()
                train_loss += loss.item()
                count += 1
                progress_bar.set_postfix({"loss": round(train_loss / count, 4)})
                train_y = train_y + list(y.detach().cpu().numpy())
                pred_train_y = pred_train_y + list(np.argmax(y_pred.detach().cpu().numpy(), axis = 1))
                
#                 train_y = train_y + list(np.round(y.detach().cpu().numpy()))
#                 pred_train_y = pred_train_y + list(np.round(torch.sigmoid(y_pred).detach().cpu().numpy()))
            
            train_loss /= count
            accuracy = f1_score(y_true=train_y, y_pred=pred_train_y, average='macro')
            
            
            # print(cr(train_y, pred_train_y))
            writer.add_scalar("train_loss", train_loss, epoch)
            writer.add_scalar("train_acc", accuracy, epoch)

           
            print(f'training accuracy: {accuracy}')
            print("\n")
            self.train_acc.append(accuracy)
          
            val_progress_bar = tqdm(self.valloader)
            val_loss = 0
            count = 0
            val_y = []
            pred_val_y = []
            val_progress_bar.set_description(f'Validating: ')
            self.model.eval()
            with torch.no_grad():
                for x, y in val_progress_bar:
                    x, y = x.to(self.device), y.to(self.device)
                    y_pred = self.model(x)
    #                 y = torch.unsqueeze(y, 1)
                    loss = criterion(y_pred, y)
                    val_loss += loss.item()
                    count += 1
                    val_progress_bar.set_postfix({"loss": round(val_loss / count, 4)})
                    val_y = val_y + list(y.detach().cpu().numpy())
                    pred_val_y = pred_val_y + list(np.argmax(y_pred.detach().cpu().numpy(), axis = 1))
    #                 val_y = val_y + list(np.round(y.detach().cpu().numpy()))
    #                 pred_val_y = pred_val_y + list(np.round(torch.sigmoid(y_pred).detach().cpu().numpy()))
            val_loss /= count
            # sched.step()
            # sched.step(metrics=val_loss)  
#             accuracy = accuracy_score(y_true=val_y, y_pred=pred_val_y)
            f1score = f1_score(y_true=val_y, y_pred=pred_val_y, average='macro')
            
            writer.add_scalar("val_loss", val_loss, epoch)
            writer.add_scalar("val_acc", f1score, epoch)
           
            print(f'Validation accuracy: {f1score}')
            self.test_acc.append(accuracy)
            if f1score > self.best_f1score:
                self.best_f1score = f1score
                self.best_val_epoch = epoch + 1
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, self.model_name))
                # print(f'Model saved at epoch; {epoch + 1}\n')
        print(f'\nBest model saved at epoch {self.best_val_epoch} with validation loss: {self.best_f1score}')
