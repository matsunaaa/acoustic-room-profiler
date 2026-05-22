import numpy as np
import soundfile as sf
import librosa


def load_audio(file_path, target_sr=44100, mono=True):
    """
    Load audio file and optionally resample/convert to mono.
    
    Parameters
    ----------
    file_path : str or file-like object
        Path to audio file or uploaded file object
    target_sr : int
        Target sample rate
    mono : bool
        Whether to convert to mono
        
    Returns
    -------
    tuple : (audio_array, sample_rate)
    """
    audio, sr = librosa.load(file_path, sr=target_sr, mono=mono)
    return audio, sr


def save_audio(audio, sr, file_path):
    """
    Save audio array to WAV file.
    
    Parameters
    ----------
    audio : np.array
        Audio samples
    sr : int
        Sample rate
    file_path : str
        Output path
    """
    audio_normalized = audio / np.max(np.abs(audio) + 1e-10)
    sf.write(file_path, audio_normalized, sr)


def resample_audio(audio, orig_sr, target_sr):
    """
    Resample audio to target sample rate.
    
    Parameters
    ----------
    audio : np.array
        Input audio
    orig_sr : int
        Original sample rate
    target_sr : int
        Target sample rate
        
    Returns
    -------
    np.array : Resampled audio
    """
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)