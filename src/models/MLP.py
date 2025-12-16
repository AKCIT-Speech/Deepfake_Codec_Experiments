import torch
from torch import nn
from lightning import LightningModule
from sklearn.metrics import roc_curve
import numpy as np
import torch.nn.functional as F

def calculate_eer(y_true, y_scores):
    # Certifique-se que os arrays não contêm NaN
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    # Encontre o ponto onde FPR e FNR são mais próximos
    abs_diff = np.abs(fnr - fpr)
    
    # Verifique se há valores válidos
    if np.all(np.isnan(abs_diff)):
        return 0.0, 0.0
    
    idx = np.nanargmin(abs_diff)
    eer = np.mean([fpr[idx], fnr[idx]])
    eer_threshold = thresholds[idx]
    
    return eer, eer_threshold

class MLPClassifier(LightningModule):
    def __init__(self, input_size, num_classes, vocab_size=4096, embedding_dim=256):
        super(MLPClassifier, self).__init__()
        self.save_hyperparameters()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(embedding_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, num_classes)
        # self.fc3 = nn.Linear(64, num_classes)

        # pos_weight = 2.0  # Classe positiva tem peso maior
        # self.loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

        # weights = torch.tensor([4.0, 1.0])
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x):
        print(f"Input shape: {x.shape}")
        x = x.long()  # Converte os índices para LongTensor
        x = self.embedding(x)
        x = x.mean(dim=1)  # Média dos embeddings se x for uma sequência
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        # x = self.relu(x)
        # x = self.fc4(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = x.long()  # Converte os índices para LongTensor
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        x = x.long()  # Converte os índices para LongTensor
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('val_acc', acc, prog_bar=True)
        return loss
    
    def test_step(self, batch, batch_idx, dataloader_idx):
        x, y = batch
        x = x.long()  # Converte os índices para LongTensor
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('test_loss', loss, prog_bar=True)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('test_acc', acc, prog_bar=True)

        y_true = y.cpu().numpy()
        y_scores = F.softmax(y_hat, dim=1)[:, 1].cpu().numpy()
        # Calcula EER
        try:
            eer, eer_threshold = calculate_eer(y_true, y_scores)
            self.log('test_eer', eer)
        except Exception as e:
            print(f"Erro ao calcular EER: {e}")
            self.log('test_eer', 0.0)
        
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)

