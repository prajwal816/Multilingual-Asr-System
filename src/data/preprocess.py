import librosa
import numpy as np
import torch
import torchaudio

def load_and_resample_audio(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio file and resample to target sample rate."""
    waveform, sr = torchaudio.load(audio_path)
    
    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
        
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
        
    return waveform.squeeze().numpy()

def clean_audio(audio: np.ndarray, top_db: int = 20) -> np.ndarray:
    """Trim leading and trailing silence from audio."""
    trimmed_audio, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed_audio

def add_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    """Add white noise to audio given an SNR in decibels."""
    audio_power = np.mean(audio ** 2)
    noise_power = audio_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
    return audio + noise

def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Peak normalize audio to [-1.0, 1.0]."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        return audio / max_val
    return audio
