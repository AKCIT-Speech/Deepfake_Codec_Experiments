import os
import glob
import numpy as np
import torchaudio
from tqdm import tqdm
from collections import namedtuple

Info = namedtuple("Info", ["length", "sample_rate", "channels"])


def get_audio_info(path: str):
    # Carrega metadata do áudio
    metadata = torchaudio.load(path, backend="soundfile")
    waveform, sample_rate = metadata
    num_frames = waveform.shape[1]
    num_channels = waveform.shape[0]
    return Info(num_frames, sample_rate, num_channels)



def get_total_dataset_length(base_dir):
    length = []
    srs = []
    channels = []

    file_paths = glob.glob(os.path.join(base_dir, '**', '*.flac'), recursive=True)
    file_paths += glob.glob(os.path.join(base_dir, '**', '*.wav'), recursive=True)

    print(f"Total audios: {len(file_paths)}")

    for file_path in tqdm(file_paths):
        audio_info = get_audio_info(file_path)
        srs.append(audio_info[1])
        channels.append(audio_info[2])
        length.append(audio_info[0]/audio_info[1])

    print("-"*50)
    print(f"Min audio length (in seconds): {min(length)} | Max audio length (in seconds): {max(length)}")
    print(f"Mean audio length (in seconds): {np.mean(length)} | Median: {np.median(length)} | Std: {np.std(length)}")
    print(f"Total amount of data (in minutes): {np.sum(length)/60}")
    print('-'*50)
    print(f"Different sample rates in audios in the dataset: {set(srs)}")
    print(f"Different number of channels in the audios in the dataset: {set(channels)}")



def main(base_dir=None):
    get_total_dataset_length(base_dir)

if __name__ == "__main__":


    base_dir = '/workspace/datasets/LA/ASVspoof2019_LA_train/' 
    main(base_dir)