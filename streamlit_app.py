import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, AudioProcessorBase, WebRtcMode, RTCConfiguration
import av
import numpy as np
import cv2
import time
import queue

# Import detector functions
from detector.video_audio_utils import resample_audio
from detector.eye_detection import extract_landmarks_from_frame, eye_aspect_ratio, mouth_opening_ratio, LEFTEYE, RIGHTEYE
from detector.lip_sync import lipsyncscore
from detector.sound_detection import speech_activity, detect_external_speech

st.set_page_config(page_title="Real-Time Interview Guard", layout="wide")

st.title("Interview Guard: Real-Time Analysis")
st.markdown("This tool analyzes your **webcam and microphone** feed in real-time.")
st.warning("Screen share analysis is not supported in this real-time mode.")

# --- WebRTC Configuration ---
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)
WEBRTC_MODE = WebRtcMode.SENDRECV

# --- Session State & Buffers ---
# We use thread-safe queues for buffering
if "audio_buffer_16k" not in st.session_state:
    st.session_state.audio_buffer_16k = queue.Queue()
if "mor_buffer" not in st.session_state:
    st.session_state.mor_buffer = queue.Queue() # Will store (timestamp, mor_value)

# --- Live Video Transformer ---
class LiveVideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame):
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get timestamp
        timestamp = frame.time

        # Perform landmark extraction
        landmarks = extract_landmarks_from_frame(rgb)
        
        if landmarks is not None:
            ear_left = eye_aspect_ratio(landmarks, LEFTEYE)
            ear_right = eye_aspect_ratio(landmarks, RIGHTEYE)
            ear = (ear_left + ear_right) / 2
            mor = mouth_opening_ratio(landmarks)

            # --- Buffer Data ---
            # Add to queue for external analysis
            st.session_state.mor_buffer.put((timestamp, mor))

            # --- Draw Overlays ---
            cv2.putText(img, f"EAR: {ear:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(img, f"MOR: {mor:.3f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(img, "Face not detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # Put a NaN or marker value if face is lost
            st.session_state.mor_buffer.put((timestamp, 0.0)) # Use 0.0 for no face

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- Live Audio Processor ---
class LiveAudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.target_sr = 16000 # for WebRTC VAD

    def recv(self, frame: av.AudioFrame):
        # WebRTC audio is usually 48kHz, mono or stereo
        src_sr = frame.sample_rate
        audio_nd = frame.to_ndarray()
        
        # Downmix to mono if stereo
        if audio_nd.ndim == 2:
            audio_nd = audio_nd.mean(axis=1)
            
        # Convert to float32 (standard for librosa)
        # s16 -> float32
        if audio_nd.dtype == np.int16:
            audio_float = audio_nd.astype(np.float32) / 32768.0
        else:
            audio_float = audio_nd.astype(np.float32) # Assume already float if not int16
        
        # Resample to 16kHz
        audio_16k = resample_audio(audio_float, src_sr, self.target_sr)
        
        # --- Buffer Data ---
        # Add to queue for external analysis
        # We put the array and its duration
        duration_s = len(audio_16k) / self.target_sr
        st.session_state.audio_buffer_16k.put((frame.time, audio_16k))

        # Return original frame (no sound modification)
        return frame

# --- Helper Function to Get Data from Queues ---
def get_buffered_data(max_duration_s=10.0):
    """
    Gets all data from queues and keeps the last `max_duration_s` seconds.
    """
    mor_series = []
    mor_times = []
    audio_wave = []
    
    now = time.time()
    
    # Process MOR buffer
    while not st.session_state.mor_buffer.empty():
        t, mor = st.session_state.mor_buffer.get()
        if t > now - max_duration_s:
            mor_times.append(t)
            mor_series.append(mor)

    # Process Audio buffer
    audio_chunks = []
    audio_times = []
    while not st.session_state.audio_buffer_16k.empty():
        t, chunk = st.session_state.audio_buffer_16k.get()
        if t > now - max_duration_s:
            audio_times.append(t)
            audio_chunks.append(chunk)

    # Reconstruct audio wave
    if audio_chunks:
        # Sort by timestamp just in case
        sorted_audio = sorted(zip(audio_times, audio_chunks), key=lambda x: x[0])
        audio_wave = np.concatenate([chunk for t, chunk in sorted_audio])
    else:
        audio_wave = np.array([], dtype=np.float32)
        
    # Convert times to be relative (start from 0)
    if mor_times:
        min_time = min(mor_times)
        mor_times = [t - min_time for t in mor_times]
    
    return np.array(mor_series), np.array(mor_times), audio_wave, 16000 # 16k SR


# --- Main App Layout ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Camera Feed")
    webrtc_ctx = webrtc_streamer(
        key="live-analysis",
        mode=WEBRTC_MODE,
        rtc_configuration=RTC_CONFIGURATION,
        video_transformer_factory=LiveVideoTransformer,
        audio_processor_factory=LiveAudioProcessor,
        media_stream_constraints={"video": True, "audio": True},
    )

with col2:
    st.subheader("Live Analytics")
    st.caption("Click the button to analyze the last ~10 seconds of buffered data.")
    
    placeholder = st.empty()

    if webrtc_ctx.state.playing:
        if st.button("Run Real-Time Analysis"):
            # 1. Get data from buffers
            mor_series, mor_times, audio_wave, audio_sr = get_buffered_data(max_duration_s=10.0)

            if len(mor_series) < 20 or len(audio_wave) < audio_sr: # Need at least 1s audio
                with placeholder.container():
                    st.warning("Not enough buffered data. Please wait a few more seconds.")
            else:
                # 2. Run Lip-Sync Analysis
                ls_results = lipsyncscore(mor_series, mor_times, audio_wave, audio_sr)
                
                # 3. Run Sound Analysis (VAD, External Speech)
                vad_flags, vad_times = speech_activity(audio_wave, audio_sr)
                ext_speech_segments = detect_external_speech(
                    vad_flags, vad_times, 
                    mor_series, mor_times,
                    min_duration_s=1.0 # Look for 1s+ segments
                )

                # 4. Display Results
                with placeholder.container():
                    st.info(f"Analyzed {len(mor_series)} video frames and {len(audio_wave)/audio_sr:.2f}s of audio.")
                    
                    st.markdown("---")
                    st.markdown("**Lip-Sync Check**")
                    st.write(f"**Correlation:** `{ls_results['corr']:.3f}` (Higher is better)")
                    st.write(f"**A/V Lag:** `{ls_results['lag_frames'] * 20} ms` (Close to 0 is better)")
                    if ls_results['flags']:
                        for flag in ls_results['flags']:
                            st.error(f"🚩 {flag}")
                    else:
                        st.success("✅ Lip-sync appears normal.")
                        
                    st.markdown("---")
                    st.markdown("**Sound Check**")
                    if len(ext_speech_segments) > 0:
                        st.error(f"🚩 Detected {len(ext_speech_segments)} segment(s) of speech while mouth was closed.")
                        st.write("Timestamps (relative):", ext_speech_segments)
                    else:
                        st.success("✅ No external speech detected.")
                        
    else:
        st.info("Start the WebRTC streamer to begin analysis.")