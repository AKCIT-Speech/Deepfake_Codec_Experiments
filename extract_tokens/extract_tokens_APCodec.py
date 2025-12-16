import os
import glob
import argparse
import json
from typing import List, Tuple
from os.path import exists, basename, join, relpath, dirname

import pandas as pd
from tqdm import tqdm
import torch
import librosa
import numpy as np

# Assumindo que os módulos do AP Codec estão disponíveis
from APCodec.models import Encoder

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

def amp_pha_specturm(y, n_fft, hop_size, win_size):

    hann_window=torch.hann_window(win_size).to(y.device)

    stft_spec=torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window,center=True, return_complex=False) #[batch_size, n_fft//2+1, frames, 2]

    rea=stft_spec[:,:,:,0] #[batch_size, n_fft//2+1, frames]
    imag=stft_spec[:,:,:,1] #[batch_size, n_fft//2+1, frames]

    log_amplitude=torch.log(torch.abs(torch.sqrt(torch.pow(rea,2)+torch.pow(imag,2)))+1e-5) #[batch_size, n_fft//2+1, frames]
    phase=torch.atan2(imag,rea) #[batch_size, n_fft//2+1, frames]

    return log_amplitude, phase, rea, imag

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict


def load_model(config_path: str, checkpoint_path: str) -> Tuple[Encoder, AttrDict]:
    with open(config_path) as f:
        data = f.read()
    
    h = AttrDict(json.loads(data))
    
    encoder = Encoder(h).to(device)
    state_dict_encoder = load_checkpoint(checkpoint_path, device)
    encoder.load_state_dict(state_dict_encoder['encoder'])
    encoder.eval()
    
    return encoder, h


def extract_apcodec_tokens(
    filelist: List[str],
    input_dir: str,
    output_dir: str,
    encoder: Encoder,
    h: AttrDict
) -> None:
    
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

        # Load audio with librosa
        raw_wav, _ = librosa.load(filepath, sr=h.sampling_rate, mono=True)
        raw_wav = torch.FloatTensor(raw_wav).to(device)
        
        # Extract amplitude and phase spectrum
        logamp, pha, _, _ = amp_pha_specturm(
            raw_wav.unsqueeze(0), 
            h.n_fft, 
            h.hop_size, 
            h.win_size
        )
        
        # Extract latent tokens
        with torch.no_grad():
            latent, _, _ = encoder(logamp, pha)
        
        print(f"Extracted tokens from {filepath}, shape: {latent.shape}")
        
        # Saving tokens with the same subdirectory structure
        output_filename = basename(filepath).split(".")[0] + ".pt"
        output_filepath = join(output_subdir, output_filename)
        torch.save(latent.cpu(), output_filepath)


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
        "-cfg",
        "--config-path",
        required=True,
        help="Path to config.json file",
    )
    parser.add_argument(
        "-ckpt",
        "--checkpoint-path",
        required=True,
        help="Path to encoder checkpoint file",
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

    encoder, h = load_model(args.config_path, args.checkpoint_path)
    extract_apcodec_tokens(filelist, input_dir, output_dir, encoder, h)


if __name__ == "__main__":
    main()
