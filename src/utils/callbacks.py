from lightning.pytorch.callbacks import Callback

import torch
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os


class ConfusionMatrixCallback(Callback):
    def __init__(self, class_names):
        self.class_names = class_names

    def on_test_end(self, trainer, pl_module):
        all_preds = []
        all_labels = []
        test_loaders = trainer.test_dataloaders
        for i, test_loader in enumerate(test_loaders):
            pl_module.eval()
            with torch.no_grad():
                for tokens, labels in test_loader:
                    tokens, labels = tokens.to(pl_module.device), labels.to(pl_module.device)
                    outputs = pl_module(tokens)
                    _, preds = torch.max(outputs, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            cm = confusion_matrix(all_labels, all_preds)
            self.plot_confusion_matrix(cm, "mlp", i)

    def plot_confusion_matrix(self, cm, name, i):
        os.makedirs('plots', exist_ok=True)
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=self.class_names, yticklabels=self.class_names)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.savefig(f'plots/{name}_confusion_matrix_{i}.png')