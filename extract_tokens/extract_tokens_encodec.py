import os
import glob
import argparse
from typing import List, Tuple
from os.path import exists, basename, join, relpath, dirname

import pandas as pd
from tqdm import tqdm
import torch
import torchaudio
from transformers import EncodecModel, AutoProcessor


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_name: str = "encodec_24khz") -> Tuple[EncodecModel, AutoProcessor]:
    model_path = None
    if model_name == "encodec_24khz":
        model_path = "facebook/encodec_24khz"
    elif model_name == "encodec_48khz":
        model_path = "facebook/encodec_48khz"
    
    processor = AutoProcessor.from_pretrained(model_path)
    model = EncodecModel.from_pretrained(model_path)
    model.eval()
    model = model.to(device)
    return model, processor


def extract_encodec_tokens(
    filelist: List[str],
    input_dir: str,
    output_dir: str,
    model_name: str
) -> None:
    model, processor = load_model(model_name)
    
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

        audio_data, sr = torchaudio.load(filepath)
        # If stereo, convert to mono
        if audio_data.dim() > 1:
            audio_data = audio_data.mean(dim=0)

        # Resample to model's sampling rate
        target_sr = processor.sampling_rate
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            audio_data = resampler(audio_data)

        audio_data = audio_data.squeeze().cpu().numpy()
        
        # Pre-process the inputs
        inputs = processor(
            raw_audio=audio_data,
            sampling_rate=target_sr,
            return_tensors="pt"
        ).to(device)
        
        # Extract discrete codebook tokens
        with torch.no_grad():
            encoder_outputs = model.encode(
                inputs["input_values"],
                inputs["padding_mask"]
            )
            audio_codes = encoder_outputs.audio_codes
        
        # Saving tokens with the same subdirectory structure
        output_filename = basename(filepath).split(".")[0] + ".pt"
        output_filepath = join(output_subdir, output_filename)
        torch.save(audio_codes.cpu(), output_filepath)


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
        choices=[
            "encodec_24khz",
            "encodec_48khz"
        ],
        default="encodec_24khz",
        help="Model name",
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

    extract_encodec_tokens(filelist, input_dir, output_dir, args.model_name)


if __name__ == "__main__":
    main()
