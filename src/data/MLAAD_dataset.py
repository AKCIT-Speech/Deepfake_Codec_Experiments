import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from glob import glob
import os

def count_npz_files(directory):
    count = 0
    selected_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".npz"):
                count += 1
                selected_files.append(os.path.join(root, file))  # Imprime o caminho completo do arquivo
    return selected_files

class MLAADTokensDataset(Dataset):
    def __init__(self, tokens_dir, spoof=False, transform=None):
        """
        Dataset para carregar áudios e preparar para treinamento.

        Parâmetros:
        - txt_file (str): Caminho para o arquivo .txt contendo os nomes dos arquivos e rótulos.
        - tokens_dir (str): Diretório base onde os áudios estão localizados.
        - transform (callable, optional): Função de transformação a ser aplicada nos tokens.
        """
        # Carregar os nomes dos arquivos e rótulos
        wavs = glob(f"{tokens_dir}/**/*.npz", recursive=True)
        # wavs = count_npz_files(tokens_dir)
        print(f"Found {len(wavs)} files")
        self.dataframe = pd.DataFrame(wavs, columns=['AUDIO_FILE_NAME'])
        if spoof:
            self.dataframe['LABEL'] = 1
        else: 
            self.dataframe['LABEL'] = 0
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
        audio_file = self.dataframe['AUDIO_FILE_NAME'][idx]
        label = self.dataframe['LABEL'][idx]

        # Carregar os tokens do áudio
        tokens, features, tokens_len = self.load_tokens(audio_file)

        # Aplicar transformações, se houver
        if self.transform:
            tokens = self.transform(tokens)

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
        return tokens_data['tokens'], tokens_data['features'], tokens_data['bandwidth_id']