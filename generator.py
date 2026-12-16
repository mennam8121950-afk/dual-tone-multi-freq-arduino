import numpy as np
from config import FS, DURATION, PAUSE, DTMF_FREQS, VALID_DIGITS
from audio_io import save_wav


# ==========================================
# GENERATE DTMF SIGNAL
# ==========================================
def generate_signal(digits):
    if not digits:
        print("Please enter digits.")
        return None

    if any(digit not in VALID_DIGITS for digit in digits):
        print("Invalid characters! Use only 0-9, * and #.")
        return None

    signal = []
    num_samples = int(FS * DURATION)
    pause_samples = int(FS * PAUSE)
    t = np.arange(num_samples) / FS
    silence = np.zeros(pause_samples)

    for digit in digits:
        f1, f2 = DTMF_FREQS[digit]
        tone = (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)) / 2
        signal.extend(tone)
        signal.extend(silence)

    result = np.array(signal, dtype=float)

    print("\nGenerated digits:", digits)
    print("Number of digits:", len(digits))

    save_wav("original.wav", result)
    return result