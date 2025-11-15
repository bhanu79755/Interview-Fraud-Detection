import numpy as np
import webrtcvad
import librosa

def speech_activity(audio_wave_16k: np.ndarray, sr: int, aggressiveness=2, frame_ms=30):
    """
    Voice Activity Detection via WebRTC VAD.
    Assumes audio is resampled to 16kHz.
    Returns binary VAD per frame and timestamps.
    """
    if sr != 16000:
        raise ValueError("WebRTC VAD requires 16000 Hz sample rate.")
        
    vad = webrtcvad.Vad(aggressiveness)
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(audio_wave_16k) // frame_len
    flags = []
    times = []
    
    for i in range(n_frames):
        seg = audio_wave_16k[i * frame_len : (i + 1) * frame_len]
        
        # 16-bit PCM conversion
        pcm_16 = (seg * 32767).astype(np.int16)
        
        # Ensure segment is correct length for VAD
        if len(pcm_16) < frame_len:
            continue
            
        try:
            # VAD expects bytes
            is_speech = vad.is_speech(pcm_16.tobytes(), sr)
        except Exception:
            is_speech = False # if sr not supported or other error
            
        flags.append(1 if is_speech else 0)
        times.append(i * frame_ms / 1000.0)
        
    return np.array(flags), np.array(times)

def detect_external_speech(vad_flags, vad_times, mor_series, mor_times, threshold_mor=0.12, min_duration_s=1.0, frame_ms=30):
    """
    Flags speech while mouth is visually closed for continuous duration.
    """
    # Resample MOR to VAD timestamps
    mor_resampled = np.interp(vad_times, mor_times, mor_series, left=0, right=0)
    
    window_frames = int(min_duration_s * 1000 / frame_ms)
    flags = []
    n = len(vad_flags)
    i = 0
    
    while i < n - window_frames:
        segment_vad = vad_flags[i : i + window_frames]
        segment_mor = mor_resampled[i : i + window_frames]
        
        # Check if:
        # 1. Speech is detected in most of the window
        # 2. Mouth is closed in most of the window
        if segment_vad.mean() > 0.6 and np.mean(segment_mor) < threshold_mor:
            # Flag this segment
            flags.append((vad_times[i], vad_times[i+window_frames-1]))
            i += window_frames # Skip window
        else:
            i += 1
            
    return flags