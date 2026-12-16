from scipy.signal import butter, sosfiltfilt, sosfilt, firwin, filtfilt, lfilter
from config import FS


# ==========================================
# APPLY FIR AND IIR FILTERS
# ==========================================
def apply_filters(signal):
    fir_coeff = firwin(101, [650, 1600], pass_zero=False, fs=FS)
    if len(signal) > 303:
        fir_signal = filtfilt(fir_coeff, [1.0], signal)
    else:
        fir_signal = lfilter(fir_coeff, [1.0], signal)

    iir_coeff = butter(5, [650, 1600], btype='bandpass', fs=FS, output='sos')
    if len(signal) > 100:
        iir_signal = sosfiltfilt(iir_coeff, signal)
    else:
        iir_signal = sosfilt(iir_coeff, signal)

    return fir_signal, iir_signal