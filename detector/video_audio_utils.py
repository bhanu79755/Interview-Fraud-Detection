import cv2
import numpy as np
import math  # Added this import
from moviepy.editor import VideoFileClip
from typing import Tuple, List, Dict
from scipy.signal import resample  # This import is correct

def computeshorttimeenergy(x: np.ndarray, sr: int, win_ms: int = 40, hop_ms: int = 20):
    """
    Short-Time Energy (STE) sequence for audio.
    """
    win = int(sr * win_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    
    if len(x) < win:
        return np.array([0.0]), np.array([0.0])

    n_frames = 1 + max(0, (len(x) - win) // hop)
    energy = np.zeros(n_frames, dtype=np.float32)
    
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        energy[i] = np.sum(seg ** 2)
        
    times = np.arange(n_frames) * (hop / sr)
    
    # Normalize
    if energy.max() > 0:
        energy = energy / energy.max()
    return energy, times

def temporalalignseries(series_a: np.ndarray, series_b: np.ndarray, max_lag: int = 50):
    """
    Computes normalized cross-correlation and lag between two sequences.
    Returns (best_corr, lag_in_frames), lag positive means b lags behind a.
    """
    a = (series_a - np.mean(series_a)) / (np.std(series_a) + 1e-8)
    b = (series_b - np.mean(series_b)) / (np.std(series_b) + 1e-8)
    
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0

    lags = np.arange(-max_lag, max_lag + 1)
    best_corr = -1.0
    best_lag = 0

    for lag in lags:
        try:
            if lag >= 0:
                if len(a[lag:]) > 1 and len(b[:len(b) - lag]) > 1:
                    corr = np.corrcoef(a[lag:], b[:len(b) - lag])[0, 1]
                else:
                    corr = 0
            else:
                if len(a[:len(a) + lag]) > 1 and len(b[-lag:]) > 1:
                    corr = np.corrcoef(a[:len(a) + lag], b[-lag:])[0, 1]
                else:
                    corr = 0
            
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        except ValueError: # Handle cases where arrays are constant
            return 0.0, 0
            
    return float(best_corr), int(best_lag)

def resample_audio(audio_wave: np.ndarray, src_sr: int, target_sr: int = 16000):
    """
    Resamples audio waveform to target_sr.
    """
    if src_sr == target_sr:
        return audio_wave

    try:
        # --- Start of changes ---
        
        # Calculate the new number of samples
        num_samples = math.ceil(len(audio_wave) * target_sr / src_sr)

        # Use resample() with the calculated number of samples
        audio_resampled = resample(audio_wave, num_samples)
        
        # --- End of changes ---
        
        return audio_resampled.astype(np.float32)
    except Exception as e:
        print(f"Error during resampling: {e}")
        return audio_wave.astype(np.float32)  # Fallback to original if error