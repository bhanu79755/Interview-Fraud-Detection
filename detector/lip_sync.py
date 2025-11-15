import numpy as np
from typing import Dict
from .video_audio_utils import computeshorttimeenergy, temporalalignseries

def resample_series(x: np.ndarray, src_times: np.ndarray, target_times: np.ndarray):
    """
    Resample x from src_times to target_times via linear interpolation.
    """
    if len(x) == 0 or len(src_times) == 0 or len(target_times) == 0:
        return np.array([0.0] * len(target_times))
    # Ensure src_times is monotonically increasing
    if not np.all(np.diff(src_times) >= 0):
        # Sort x and src_times together if times are not sorted
        sorted_indices = np.argsort(src_times)
        src_times = src_times[sorted_indices]
        x = x[sorted_indices]
        
    return np.interp(target_times, src_times, x, left=0.0, right=0.0)

def lipsyncscore(mor_series, mor_times, audio_wave, audio_sr, win_ms=40, hop_ms=20):
    """
    Computes correlation and lag between mouth opening (MOR) and audio energy.
    Returns dict with corr, lag frames (relative to MOR times), and flags.
    """
    ste, ste_times = computeshorttimeenergy(audio_wave, audio_sr, win_ms, hop_ms)
    
    if len(ste) == 0 or len(mor_series) == 0:
         return { "corr": 0.0, "lag_frames": 0, "flags": ["Not enough data"] }

    # Resample MOR to match the STE timestamps
    mor_resampled = resample_series(np.array(mor_series), np.array(mor_times), np.array(ste_times))
    
    corr, lag = temporalalignseries(mor_resampled, ste, max_lag=20) # max lag 20*hop_ms = 400ms

    # Heuristics for flagging lip-sync issues
    flags = []
    if corr < 0.3:
        flags.append("Low audio–video correlation (possible voice dubbing or desync).")
    if abs(lag) > 5: # 5 frames * 20ms hop = 100ms
        flags.append(f"Significant A/V lag detected ({lag * hop_ms} ms).")

    return {
        "corr": float(corr),
        "lag_frames": int(lag),
        "flags": flags,
    }