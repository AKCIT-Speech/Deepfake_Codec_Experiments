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
from xcodec2.modeling_xcodec2 import XCodec2Model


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

def load_model(model_name: str = "xcodec2") -> XCodec2Model:
    model_path = "HKUSTAudio/xcodec2"
    
    model = XCodec2Model.from_pretrained(model_path)
    model.eval()
    model = model.to(device)
    return model


def extract_xcodec2_tokens(
    filelist: List[str],
    input_dir: str,
    output_dir: str,
    model_name: str
) -> None:
    model = load_model(model_name)
    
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

        # Load audio with soundfile
        wav, sr = sf.read(filepath)
        
        # Resample to 16kHz (XCodec2 only supports 16kHz speech)
        target_sr = 16000
        if sr != target_sr:
            wav_tensor = torch.from_numpy(wav).float()
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            wav_tensor = resampler(wav_tensor)
            wav = wav_tensor.numpy()
        
        # Convert to tensor and add batch dimension
        wav = cut_or_pad_audio(wav, target_length=16000 * 3).squeeze(0).numpy()  # 3 seconds
        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)  # Shape: (1, T)
        wav_tensor = wav_tensor.to(device)
        
        # Extract discrete codebook tokens
        with torch.no_grad():
            vq_code = model.encode_code(input_waveform=wav_tensor)
        
        # Saving tokens with the same subdirectory structure
        
        
        torch.save(vq_code.cpu(), output_filepath)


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
        "-m",
        "--model-name",
        default="xcodec2",
        help="Model name (xcodec2)",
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

    filelist = glob.glob(os.path.join(input_dir, "**", "*.wav"), recursive=True)

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        filelist = df[args.column_name].tolist()

    os.makedirs(output_dir, exist_ok=True)

    extract_xcodec2_tokens(filelist, input_dir, output_dir, args.model_name)


if __name__ == "__main__":
    main()