import numpy as np
import soundfile as sf
import torch


def load_tokens(tokens_path):
    """
    Carrega os tokens de um arquivo .pt.

    Parâmetros:
    - tokens_path (str): Caminho para o arquivo .pt contendo os tokens.

    Retorna:
    - tokens (torch.Tensor): Tokens carregados.
    """
    tokens = torch.load(tokens_path, map_location='cpu')
    return tokens

if __name__ == "__main__":
    # Exemplo de uso da função load_tokens
    tokens_path = "examples/silence_1s.pt"
    tokens = load_tokens(tokens_path)
    print("Tokens carregados:", tokens)
    print("Forma dos tokens:", tokens.shape)