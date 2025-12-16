import os
import glob
import argparse
from typing import List, Tuple
from os.path import exists, basename, join, relpath, dirname
import numpy as np

import pandas as pd
from tqdm import tqdm
import torch
import torchaudio
import soundfile as sf


import sys
from pathlib import Path

# Add WavTokenizer directory to path
wavtokenizer_dir = Path(__file__).resolve().parent.parent.parent / "WavTokenizer"
sys.path.insert(0, str(wavtokenizer_dir))

from decoder.pretrained import WavTokenizer
from encoder.utils import convert_audio


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def cut_or_pad_audio(audio, target_length, padding_value=0):
    """
    Ajusta o comprimento de um tensor de áudio de forma [1, N],
    cortando ou preenchendo nas extremidades.

    Parâmetros:
    - audio (torch.Tensor): Sinal de áudio no formato [1, N].
    - target_length (int): Comprimento desejado (N-alvo).
    - padding_value (int ou float): Valor usado para preenchimento, padrão é 0.

    Retorno:
    - torch.Tensor: Sinal ajustado ao comprimento desejado [1, target_length].
    """

    if isinstance(audio, (np.ndarray, list, tuple)):
        audio = torch.from_numpy(audio).unsqueeze(dim=0)

    # Confirme que o áudio tem a forma esperada
    if audio.dim() != 2 or audio.size(0) != 1:
        raise ValueError("O tensor de áudio deve ter a forma [1, N]")

    current_length = audio.size(1)

    if current_length > target_length:
        # Corte centralizado
        start_idx = (current_length - target_length) // 2
        return audio[:, start_idx:start_idx + target_length]

    elif current_length < target_length:
        # Padding centralizado
        pad_left = (target_length - current_length) // 2
        pad_right = target_length - current_length - pad_left
        return torch.nn.functional.pad(audio, (pad_left, pad_right), "constant", padding_value)

    else:
        # Já está no tamanho correto
        return audio

def load_model(config_path: str, model_path: str) -> WavTokenizer:
    model = WavTokenizer.from_pretrained0802(config_path, model_path)
    model.eval()
    model = model.to(device)
    return model


def extract_wavtokenizer_tokens(
    filelist: List[str],
    input_dir: str,
    output_dir: str,
    config_path: str,
    model_path: str
) -> None:
    model = load_model(config_path, model_path)
    
    for filepath in tqdm(filelist, desc="Extracting tokens"):
        # Load audio file
        if not exists(filepath):
            print("file {} doesnt exist!".format(filepath))
            continue

        # Determine the relative path structure
        rel_path = relpath(filepath, input_dir)
        # Get the subdirectory structure
        sub_dir = dirname(rel_path)
        # Create the same subdirectory structure in output_dir
        output_subdir = join(output_dir, sub_dir)
        os.makedirs(output_subdir, exist_ok=True)

        output_filename = basename(filepath).split(".")[0] + ".pt"
        output_filepath = join(output_subdir, output_filename)

        if exists(output_filepath):
            continue

        # Load audio with torchaudio
        wav, sr = torchaudio.load(filepath)
        
        # Convert to 24kHz mono (WavTokenizer uses 24kHz)
        target_sr = 24000
        wav = convert_audio(wav, sr, target_sr, 1)
        
        # Cut or pad to 3 seconds
        wav = cut_or_pad_audio(wav, target_length=target_sr * 3, padding_value=0)
        wav = wav.to(device)
        
        # Extract discrete codebook tokens
        bandwidth_id = torch.tensor([0]).to(device)
        with torch.no_grad():
            features, discrete_code = model.encode_infer(wav, bandwidth_id=bandwidth_id)
        
        # Save tokens with bandwidth_id
        torch.save(discrete_code.cpu(), output_filepath)
        # discrete_code_np = discrete_code.cpu().numpy()
        # bandwidth_id_np = bandwidth_id.cpu().numpy()
        # np.savez(output_filepath, tokens=discrete_code_np, bandwidth_id=bandwidth_id_np)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-b",
        "--base-dir",
        required=True,
        help="Path to the base directory"
    )
    parser.add_argument(
        "-i",
        "--input-dir-name",
        required=True,
        help="Name of the input directory, inside the base directory",
    )
    parser.add_argument(
        "-o",
        "--output-dir-name",
        default="output_tokens",
        help="Name of output directory",
    )
    parser.add_argument(
        "-config",
        "--config-path",
        required=True,
        help="Path to WavTokenizer config file",
    )
    parser.add_argument(
        "-model",
        "--model-path",
        required=True,
        help="Path to WavTokenizer model checkpoint",
    )
    parser.add_argument(
        "-c",
        "--input-csv",
        help="Metadata filepath",
    )
    parser.add_argument(
        "-col",
        "--column-name",
        default="filename",
        help="Column name of the csv file",
    )
    args = parser.parse_args()

    input_dir = os.path.join(args.base_dir, args.input_dir_name)
    output_dir = os.path.join(args.base_dir, args.output_dir_name)

    filelist = glob.glob(os.path.join(input_dir, "**", "*.flac"), recursive=True)

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        filelist = df[args.column_name].tolist()

    os.makedirs(output_dir, exist_ok=True)

    extract_wavtokenizer_tokens(filelist, input_dir, output_dir, args.config_path, args.model_path)


if __name__ == "__main__":
    main()