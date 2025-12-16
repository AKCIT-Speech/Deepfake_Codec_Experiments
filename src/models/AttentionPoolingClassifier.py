import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from lightning import LightningModule
from sklearn.metrics import accuracy_score, f1_score, average_precision_score
import numpy as np
from .MLP import calculate_eer

class AttentionPoolingHead(nn.Module):
    def __init__(self, embed_dim):
        super(AttentionPoolingHead, self).__init__()
        self.embed_dim = embed_dim
        self.attention_layer = nn.Linear(embed_dim, 1)
        
    def forward(self, input_tensor):
        print(input_tensor.view(input_tensor.shape[0], input_tensor.shape[1], 1).shape)
        # input_tensor: (batch_size, seq_length, embed_dim)
        batch_size, seq_length = input_tensor.shape
        embed_dim = 1
        input_tensor = torch.randn(batch_size, seq_length, embed_dim).to(input_tensor.device)
        print(f"Batch size: {batch_size}, Sequence length: {seq_length}, Embedding dimension: {embed_dim}")
        attention_scores = self.attention_layer(input_tensor).squeeze(-1)
        print(attention_scores.shape)
        attention_weights = F.softmax(attention_scores, dim=-1)
        weighted_input = torch.bmm(input_tensor.transpose(1, 2), attention_weights.unsqueeze(-1)).squeeze(-1)
        return weighted_input

class AttentionPoolingClassifier(nn.Module):
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.attention_pooling_head = AttentionPoolingHead(embed_dim)
        self.classification_layer = nn.Linear(embed_dim, num_classes)

    def forward(self, input_tensor):
        pooled_output = self.attention_pooling_head(input_tensor)
        logits = self.classification_layer(pooled_output)
        return logits

class LightningAttentionPoolingClassifier(LightningModule):
    def __init__(self, embed_dim, num_classes, learning_rate=1e-4, is_multilabel=False):
        super().__init__()
        self.model = AttentionPoolingClassifier(embed_dim, num_classes)
        self.learning_rate = learning_rate
        self.is_multilabel = is_multilabel
        self.criterion = nn.BCELoss() if is_multilabel else nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        if self.is_multilabel:
            labels = labels.type(torch.float32)
        loss = self.criterion(outputs, labels)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        if self.is_multilabel:
            labels = labels.type(torch.float32)
        loss = self.criterion(outputs, labels)
        self.log('val_loss', loss)
        preds = torch.argmax(outputs, dim=1) if not self.is_multilabel else (outputs > 0.5).int()
        acc = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())
        self.log('val_accuracy', acc)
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
        optimizer = AdamW(self.parameters(), lr=self.learning_rate)
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, step / 1000) if step <= 1000 else max(0.0, 1.0 - (step - 1000) / (10000 - 1000)))
        return [optimizer], [scheduler]

    # def training_epoch_end(self, outputs):
    #     avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
    #     self.log('avg_train_loss', avg_loss)

    # def validation_epoch_end(self, outputs):
    #     avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
    #     self.log('avg_val_loss', avg_loss)

    # def test_epoch_end(self, outputs):
    #     avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
    #     self.log('avg_test_loss', avg_loss)