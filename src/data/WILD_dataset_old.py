import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os 


class WILDTokensDataset(Dataset):
    def __init__(self, csv_file, tokens_dir, transform=None):
        """
        Dataset para carregar áudios e preparar para treinamento.

        Parâmetros:
        - csv_file (str): Caminho para o arquivo .csv contendo os nomes dos arquivos e rótulos.
        - tokens_dir (str): Diretório base onde os áudios estão localizados.
        - transform (callable, optional): Função de transformação a ser aplicada nos tokens.
        """
        self.dataframe = pd.read_csv(csv_file)
        # self.dataframe.drop(self.dataframe.columns[[1]], inplace=True)
        self.dataframe.columns = ['AUDIO_FILE_NAME','speaker', 'LABEL']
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
        audio_file = f"{self.tokens_dir}/{os.path.splitext(self.dataframe['AUDIO_FILE_NAME'][idx])[0]}.npz"
        label = self.dataframe['LABEL'][idx]

        # Carregar os tokens do áudio
        tokens, tokens_len = self.load_tokens(audio_file)

        # Aplicar transformações, se houver
        if self.transform:
            tokens = self.transform(tokens)

        # Remapear a label de 'bonafide' para 0 e qualquer outra coisa para 1
        if label == 'bona-fide':
            label = 0
        else:
            label = 1

        label = torch.tensor(label, dtype=torch.long)

        return torch.tensor(tokens, dtype=torch.float32).squeeze(0).squeeze(0), label

    def load_tokens(self, tokens_path):
        """
        Carrega os tokens de um arquivo .npz.

        Parâmetros:
        - tokens_path (str): Caminho para o arquivo .npz contendo os tokens.

        Retorna:
        - tokens (torch.Tensor): Tokens carregados.
        - tokens_len (int): Comprimento dos tokens.
        """
        tokens_data = np.load(tokens_path)
        return tokens_data['tokens'], tokens_data['bandwidth_id']