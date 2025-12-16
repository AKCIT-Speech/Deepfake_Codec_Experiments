import torch
from lightning import Trainer, Callback
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

from data.LA_dataset_old import LATokensDataset
from data.WILD_dataset_old import WILDTokensDataset
from data.MLAAD_dataset import MLAADTokensDataset


# Import model
from models.MLP import MLPClassifier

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

def main():
    # Setups
    torch.manual_seed(0)
    batch_size = 128
    epochs = 20
    max_length = 151  # Adjust based on the tokenized input length
    codec_model = 'wavtokenizer_tokens'

    # Prepare data
    split = 'train'
    tokens_dir = f"/workspace/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trn.txt"
    train_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'dev'
    tokens_dir = f"/workspace/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    val_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'eval'
    tokens_dir = f"/workspace/datasets/LA/{codec_model}_{split}"
    txt_file = f"/workspace/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
    test_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

    split = 'eval'
    tokens_dir = f"/workspace/datasets/release_in_the_wild/{codec_model}"
    txt_file = f"/workspace/datasets/release_in_the_wild/meta.csv"
    wild_set = WILDTokensDataset(csv_file=txt_file, tokens_dir=tokens_dir)

    # Set up data loaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=32)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=32)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=32)
    wild_loader = DataLoader(wild_set, batch_size=batch_size, shuffle=False, num_workers=32)

    # Train
    model = MLPClassifier(max_length, 2, vocab_size=4096)

    log_dir = "logs/mlp"  # Substitua pelo caminho desejado

    confusion_matrix_callback = ConfusionMatrixCallback(class_names=['bonafide', 'spoof'])
    trainer = Trainer(max_epochs=epochs, accelerator='gpu', devices=1, callbacks=[confusion_matrix_callback], default_root_dir=log_dir)
    trainer.fit(model, train_loader, val_loader)

    trainer.test(model, dataloaders=[test_loader, wild_loader])
    # trainer.test(model, dataloaders=[val_loader, test_loader])

if __name__ == "__main__":
    main()