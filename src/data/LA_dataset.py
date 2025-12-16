import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd


class LATokensDataset(Dataset):
    def __init__(self, txt_file, tokens_dir, transform=None):
        """
        Dataset para carregar áudios e preparar para treinamento.

        Parâmetros:
        - txt_file (str): Caminho para o arquivo .txt contendo os nomes dos arquivos e rótulos.
        - tokens_dir (str): Diretório base onde os áudios estão localizados.
        - transform (callable, optional): Função de transformação a ser aplicada nos tokens.
        """
        self.dataframe = pd.read_csv(txt_file, sep=" ", header=0)
        self.dataframe.drop(self.dataframe.columns[[0, 2, 3]], axis=1, inplace=True)
        print(f"Rótulos no txt: {txt_file}")
        self.dataframe.columns = ['AUDIO_FILE_NAME', 'LABEL']
        for label in self.dataframe['LABEL'].unique():
            count = len(self.dataframe[self.dataframe['LABEL'] == label])
            print(f"Label: {label}, Count: {count}")
        self.tokens_dir = tokens_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        """
        Obtém um item do dataset.

        Parâmetros:
        - idx (int): Índice do item a ser obtido.

        Retorna:
        - tokens (torch.Tensor): Tokens do áudio.
        - label (torch.Tensor): Rótulo correspondente.
        """
        # Obter o nome do arquivo e o rótulo
        audio_file = f"{self.tokens_dir}/flac/{self.dataframe['AUDIO_FILE_NAME'][idx]}.pt"
        label = self.dataframe['LABEL'][idx]

        # Carregar os tokens do áudio
        tokens = self.load_tokens(audio_file)

        # Aplicar transformações, se houver
        if self.transform:
            tokens = self.transform(tokens)

        # Remapear a label de 'bonafide' para 0 e qualquer outra coisa para 1
        if label == 'bonafide':
            label = 0
        else:
            label = 1

        label = torch.tensor(label, dtype=torch.long)

        # Usar o tensor diretamente ao invés de torch.tensor()
        tokens = tokens.squeeze(0).squeeze(0).float()

        return tokens, label

    def load_tokens(self, tokens_path):
        """
        Carrega os tokens de um arquivo .pt.

        Parâmetros:
        - tokens_path (str): Caminho para o arquivo .pt contendo os tokens.

        Retorna:
        - tokens (torch.Tensor): Tokens carregados.
        """
        tokens = torch.load(tokens_path, map_location='cpu')
        return tokens