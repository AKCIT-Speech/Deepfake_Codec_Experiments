import torch
from torch import nn
from lightning import LightningModule
from sklearn.metrics import roc_curve
import numpy as np
import torch.nn.functional as F
import math

def calculate_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    abs_diff = np.abs(fnr - fpr)
    
    if np.all(np.isnan(abs_diff)):
        return 0.0, 0.0
    
    idx = np.nanargmin(abs_diff)
    eer = np.mean([fpr[idx], fnr[idx]])
    eer_threshold = thresholds[idx]
    
    return eer, eer_threshold


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerClassifier(LightningModule):
    def __init__(self, config):
        """
        config = {
            "vocab_size": 65536,
            "embedding_dim": 256,
            "num_heads": 4,
            "num_layers": 2,
            "dim_feedforward": 512,
            "dropout": 0.1,
            "max_seq_length": 512,
            "num_classes": 2
        }
        """
        super(TransformerClassifier, self).__init__()
        self.save_hyperparameters()
        
        # Embedding layer
        self.embedding = nn.Embedding(config["vocab_size"], config["embedding_dim"])
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            config["embedding_dim"], 
            max_len=config.get("max_seq_length", 512),
            dropout=config.get("dropout", 0.1)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config["embedding_dim"],
            nhead=config["num_heads"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config.get("dropout", 0.1),
            activation='relu',
            batch_first=True,
            norm_first=False
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config["num_layers"]
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(config["embedding_dim"], config["embedding_dim"] // 2),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.1)),
            nn.Linear(config["embedding_dim"] // 2, config["num_classes"])
        )
        
        self.loss = nn.CrossEntropyLoss()
        
    def forward(self, x, mask=None):
        # x: [batch_size, seq_len]
        x = x.long()
        
        # Embedding: [batch_size, seq_len, embedding_dim]
        x = self.embedding(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Global average pooling over sequence dimension
        x = x.mean(dim=1)  # [batch_size, embedding_dim]
        
        # Classification
        x = self.classifier(x)
        
        return x
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        return loss
    
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        
        # Log metrics
        self.log('test_loss', loss, prog_bar=True)
        self.log('test_acc', acc, prog_bar=True)
        
        # Calculate EER
        y_true = y.cpu().numpy()
        y_scores = F.softmax(y_hat, dim=1)[:, 1].cpu().numpy()
        
        try:
            eer, eer_threshold = calculate_eer(y_true, y_scores)
            self.log('test_eer', eer, prog_bar=True)
        except Exception as e:
            print(f"Erro ao calcular EER: {e}")
            self.log('test_eer', 0.0)
        
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=1e-4,
            weight_decay=0.01
        )
        
        # Learning rate scheduler (opcional)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }