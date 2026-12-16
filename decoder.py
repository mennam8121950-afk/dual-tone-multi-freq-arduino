import numpy as np
from config import FS, FRAME, HOP, NFFT, DTMF_FREQS


# ==========================================
# FFT ANALYSIS
# ==========================================
def calculate_fft(frame):
    n = len(frame)
    window = np.hanning(n)
    windowed_signal = frame * window
    fft_values = np.abs(np.fft.rfft(windowed_signal, n=NFFT))
    frequencies = np.fft.rfftfreq(NFFT, 1 / FS)
    return frequencies, fft_values


# ==========================================
# DETECT ONE DTMF DIGIT USING FFT
# ==========================================
def detect_digit(frame):
    frequencies, magnitude = calculate_fft(frame)

    row_freqs = [697, 770, 852, 941]
    col_freqs = [1209, 1336, 1477]

    def get_peak(target_freq):
        mask = (frequencies >= target_freq - 25) & (frequencies <= target_freq + 25)
        if not np.any(mask):
            return 0.0
        return float(np.max(magnitude[mask]))

    row_power = [get_peak(f) for f in row_freqs]
    col_power = [get_peak(f) for f in col_freqs]

    row_order = np.argsort(row_power)
    col_order = np.argsort(col_power)

    row_index = row_order[-1]
    col_index = col_order[-1]

    row_max = row_power[row_index]
    col_max = col_power[col_index]

    row_second = row_power[row_order[-2]]
    col_second = col_power[col_order[-2]]

    if row_max < 1e-8 or col_max < 1e-8:
        return None

    if row_max / (row_second + 1e-12) < 1.35:
        return None

    if col_max / (col_second + 1e-12) < 1.35:
        return None

    row_freq = row_freqs[row_index]
    col_freq = col_freqs[col_index]

    for digit, frequency_pair in DTMF_FREQS.items():
        if frequency_pair == (row_freq, col_freq):
            return digit

    return None


# ==========================================
# DECODE COMPLETE SIGNAL
# ==========================================
def decode_signal(signal):
    if signal is None or len(signal) < FRAME:
        return ""

    signal = np.asarray(signal, dtype=float)
    rms_values = []

    for start in range(0, len(signal) - FRAME + 1, HOP):
        frame = signal[start:start + FRAME]
        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)

    if not rms_values:
        return ""

    max_rms = max(rms_values)
    threshold = max(0.002, max_rms * 0.12)

    labels = []
    for start in range(0, len(signal) - FRAME + 1, HOP):
        frame = signal[start:start + FRAME]
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < threshold:
            labels.append(None)
        else:
            labels.append(detect_digit(frame))

    for i in range(1, len(labels) - 1):
        if (
            labels[i] is None
            and labels[i - 1] is not None
            and labels[i - 1] == labels[i + 1]
        ):
            labels[i] = labels[i - 1]

    detected = []
    current_digit = None
    count = 0

    for label in labels:
        if label == current_digit and label is not None:
            count += 1
        else:
            if current_digit is not None and count >= 8:
                detected.append(current_digit)
            current_digit = label
            count = 1 if label is not None else 0

    if current_digit is not None and count >= 8:
        detected.append(current_digit)

    return "".join(detected)