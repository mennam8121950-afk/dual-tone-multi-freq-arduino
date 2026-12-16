import wave
import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from config import FS, RECORD_FS


# ==========================================
# SAVE WAV
# ==========================================
def save_wav(filename, signal, fs=FS):
    signal = np.asarray(signal, dtype=float)
    signal = np.clip(signal, -1, 1)
    audio = (signal * 32767).astype(np.int16)

    with wave.open(filename, 'wb') as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(fs)
        file.writeframes(audio.tobytes())

    print("Saved:", filename)


# ==========================================
# RECORD FROM MICROPHONE
# ==========================================
def record_audio():
    try:
        duration = float(input("Enter recording duration in seconds: "))
        if duration <= 0:
            print("Duration must be greater than zero.")
            return None

        print("\nRecording started...")
        print("Play your DTMF tones now.")

        recording = sd.rec(
            int(duration * RECORD_FS),
            samplerate=RECORD_FS,
            channels=1,
            dtype='float32'
        )
        sd.wait()

        signal = recording.flatten()
        signal = resample_poly(signal, 80, 441)
        signal = signal - np.mean(signal)

        peak = np.max(np.abs(signal)) if len(signal) > 0 else 0.0
        print("\nRecording finished.")
        print("Peak amplitude:", round(float(peak), 5))

        if peak < 0.003:
            print("Warning: Microphone signal is very weak.")

        save_wav("original.wav", signal)
        return signal

    except Exception as error:
        print("Microphone error:", error)
        return None