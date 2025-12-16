import torch
from torch import nn
from lightning import LightningModule
import ast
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

class Conv1DBlock(nn.Module):
    def __init__(self,
                 config,
                 in_channels=1,
                 out_channels=32,
                 kernel_size=3):
        # Inicializa a classe Conv1DBlock que herda de nn.Module
        super(Conv1DBlock, self).__init__()
        # Atributos da classe
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Define a operação de convolução
        self.conv = nn.Conv1d(
            self.in_channels,
            self.out_channels,
            stride=config["stride"],
            kernel_size=kernel_size
        )

        # Define o tipo de normalização que será utilizado
        if config["norm"] == "group_normalization":
            self.norm = nn.GroupNorm(self.in_channels, self.out_channels)
        elif config["norm"] == "batch_normalization":
            self.norm = nn.BatchNorm1d(self.out_channels)
        elif config["norm"] == "instance_normalization":
            self.norm = nn.InstanceNorm1d(self.out_channels)
        else:
            self.norm = None

        # Define a função de ativação que será utilizada
        if config["activation"] == "relu":
            self.activation = nn.ReLU()
        elif config["activation"] == "mish":
            self.activation = nn.Mish()
        else:
            raise ValueError(f"Unsupported activation: {config.activation}")

        # Define o tipo de pooling que será utilizado
        if config["pooling"]:
            self.pooling = nn.MaxPool1d(config["pooling_ks"])
        else:
            self.pooling = None

        # Define a técnica de regularização que será utilizada
        if config["dropout"] > 0:
            self.dropout = nn.Dropout1d(config["dropout"])
        else:
            self.dropout = None
            

    def forward(self, x):
        # x: [B, 1, T, num_feature]
        x = self.conv(x)
        # x: [B, n_filters, T, num_feature]
        if self.norm is not None:
            x = self.norm(x)
        x = self.activation(x)
        if self.pooling:
            x = self.pooling(x)
        if self.dropout:
            x = self.dropout(x)
        # x: [B, n_filters, T, num_feature]
        return x

class CNN1D(LightningModule):
    
    def __init__(self, config):
        super(CNN1D, self).__init__()
        
        # Adiciona a camada de embeddings
        self.embedding = nn.Embedding(config["vocab_size"], config["embedding_dim"])

        # Setup convolutional blocks
        conv_block_kernels = config["conv_block_kernels"] # Lista de tamanhos de kernel para as camadas convolucionais
        conv_block_kernels.reverse() # Inverte a lista para começar com o menor kernel
        # Cria a primeira camada convolucional
        init_layer = Conv1DBlock(config["conv_block"],
                                  in_channels=config["embedding_dim"],  # Ajusta o número de canais de entrada
                                  out_channels=config["conv_block_dims"][0],
                                  kernel_size=conv_block_kernels.pop())
        conv_blocks = [init_layer] # Lista para armazenar as camadas convolucionais
        inc = config["conv_block_dims"][0] # Número de canais de entrada para a próxima camada
        # Cria as outras camadas convolucionais
        for dim in config["conv_block_dims"][1:]:
            kernel_size = conv_block_kernels.pop()
            conv_blocks.append(Conv1DBlock(config["conv_block"],
                                            kernel_size=kernel_size,
                                            in_channels=inc,
                                            out_channels=dim))
            inc = dim
        self.conv_blocks_module = nn.Sequential(*conv_blocks)

        # Setup linear layers
        _input = torch.zeros(torch.Size(ast.literal_eval(config["input_size"]))).long()
        _input = self.embedding(_input)
        _input = _input.permute(0, 2, 1)

        # Cria um tensor para determinar o tamanho de entrada da camada totalmente conectada 1
        dummy_tensor = self.conv_blocks_module(_input)
        fc1_in = dummy_tensor.view(dummy_tensor.size(0), -1).size(1)

        # Função para criar uma camada linear com as especificações dadas
        def setup_linear_block(cfg, in_channels):
            block = []

            block = []
            dim = cfg["dim"]
            block.append(nn.Linear(in_channels, dim))
            if cfg["dropout"] > 0:
                block.append(nn.Dropout(cfg["dropout"]))
            if cfg["activation"] == "relu":
                block.append(nn.ReLU())
            else:
                raise ValueError(f'Unsupported activation: {cfg["activation"]}')

            return nn.Sequential(*block), dim

        # Cria as camadas totalmente conectadas
        self.fc1, fc2_in = setup_linear_block(config["fc1"], fc1_in)
        self.fc2, out_in = setup_linear_block(config["fc2"], fc2_in)

        # Camada de projeção para a saída
        self.proj = nn.Linear(out_in, config["num_labels"])

        self.loss = nn.CrossEntropyLoss()

    def forward(self, x):
        # Converte os IDs dos tokens em embeddings
        x = self.embedding(x.long())
        
        # Ajusta a dimensão de entrada para a camada de convolução 1D
        x = x.permute(0, 2, 1)
        
        # Passa o sinal de entrada pelas camadas convolucionais
        x = self.conv_blocks_module(x)

        # Transforma o tensor resultante em um vetor
        x = x.view(x.size(0), -1)

        # Passa o vetor pela camada totalmente conectada 1

        x = self.fc1(x)
        # Passa o vetor pela camada totalmente conectada 2
        x = self.fc2(x)

        # Passa o vetor pela camada de projeção para obter a saída
        return self.proj(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('val_acc', acc, prog_bar=True)
        return loss
    
    def test_step(self, batch, batch_idx, dataloader_idx):
        x, y = batch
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

