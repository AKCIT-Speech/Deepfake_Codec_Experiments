import numpy as np
import soundfile as sf

# Parâmetros
duration = 1  # segundos
sample_rate = 16000  # Hz (16kHz é padrão para muitos modelos de áudio)

# Gerar array de zeros (silêncio)
silence = np.zeros(int(duration * sample_rate), dtype=np.float32)

# Salvar como arquivo WAV
output_file = "silence_1s.wav"
sf.write(output_file, silence, sample_rate)

print(f"Áudio de silêncio de {duration}s salvo em: {output_file}")
print(f"Taxa de amostragem: {sample_rate} Hz")
print(f"Número de amostras: {len(silence)}")