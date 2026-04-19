
import librosa
import numpy as np

def extract_mel_patches(
    wav_path,
    sr=22050,
    n_mels=64,
    patch_sec=2.5,
    hop_length=512
):
    y, _ = librosa.load(wav_path, sr=sr)

    patch_len = int(sr * patch_sec)

    # SAFETY: very short audio
    if len(y) < patch_len:
        return np.empty((0, n_mels, 1))

    patches = []
    for i in range(0, len(y) - patch_len + 1, patch_len):
        seg = y[i:i + patch_len]

        mel = librosa.feature.melspectrogram(
            y=seg,
            sr=sr,
            n_mels=n_mels,
            hop_length=hop_length
        )

        mel = librosa.power_to_db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        patches.append(mel)

    return np.array(patches)  # (N, MELS, TIME)