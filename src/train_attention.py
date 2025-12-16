import torch
from lightning import Trainer, Callback
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

from data.LA_dataset import LATokensDataset

# Import model
from models.AttentionPoolingClassifier import LightningAttentionPoolingClassifier

class ConfusionMatrixCallback(Callback):
    def __init__(self, class_names):
        self.class_names = class_names

    def on_test_end(self, trainer, pl_module):
        all_preds = []
        all_labels = []
        test_loader = trainer.test_dataloaders[0]
        pl_module.eval()
        with torch.no_grad():
            for tokens, labels in test_loader:
                tokens, labels = tokens.to(pl_module.device), labels.to(pl_module.device)
                outputs = pl_module(tokens)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm)

    def plot_confusion_matrix(self, cm):
        os.makedirs('plots', exist_ok=True)
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=self.class_names, yticklabels=self.class_names)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.savefig('plots/mlp_confusion_matrix.png')

def main():
    # Setups
    torch.manual_seed(0)
    batch_size = 64
    epochs = 1

    # Prepare data
    split = 'train'
    tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{split}"
    txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    train_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'dev'
    tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{split}"
    txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    val_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'eval'
    tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{split}"
    txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    test_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    # Set up data loaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=51)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=51)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=51)

    # Train
    model = LightningAttentionPoolingClassifier(225, 2)
    log_dir = "logs/attention"  # Substitua pelo caminho desejado
    confusion_matrix_callback = ConfusionMatrixCallback(class_names=['bonafide', 'spoof'])
    trainer = Trainer(max_epochs=epochs, accelerator='gpu', devices=1, callbacks=[confusion_matrix_callback], default_root_dir=log_dir)
    trainer.fit(model, train_loader, val_loader)

    trainer.test(model, dataloaders=[test_loader])

if __name__ == "__main__":
    main()