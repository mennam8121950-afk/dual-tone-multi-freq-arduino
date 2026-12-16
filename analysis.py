import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, freqz, sosfreqz, firwin, butter
from config import FS
from audio_io import save_wav
from filters import apply_filters
from decoder import decode_signal


# ==========================================
# FFT FOR VISUALIZATION
# ==========================================
def get_fft(signal, fs):
    n = len(signal)
    frequencies = np.fft.rfftfreq(n, 1 / fs)
    magnitude = np.abs(np.fft.rfft(signal)) / max(n, 1)
    return frequencies, magnitude


# ==========================================
# TIME DOMAIN PLOT
# ==========================================
def plot_time_domain(signals, fs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("DTMF - Time Domain Analysis", fontsize=16)

    for ax, (signal, title) in zip(axes.flat, signals):
        time = np.arange(len(signal)) / fs
        ax.plot(time, signal)
        ax.set_title(title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])


# ==========================================
# FFT PLOT
# ==========================================
def plot_fft(signals, fs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("DTMF - FFT Analysis", fontsize=16)

    for ax, (signal, title) in zip(axes.flat, signals):
        frequencies, magnitude = get_fft(signal, fs)
        ax.plot(frequencies, magnitude)
        ax.set_title(title + " FFT")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")
        ax.set_xlim(0, 2000)
        ax.grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])


# ==========================================
# SPECTROGRAM
# ==========================================
def plot_spectrogram(signal, fs):
    fig, ax = plt.subplots(figsize=(12, 6))
    frequencies, times, Sxx = spectrogram(signal, fs)

    image = ax.pcolormesh(
        times,
        frequencies,
        10 * np.log10(Sxx + 1e-12),
        shading="auto"
    )
    ax.set_title("Spectrogram - After IIR Filter")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(0, 2000)

    fig.colorbar(image, ax=ax, label="Power (dB)")
    fig.tight_layout()


# ==========================================
# FILTER FREQUENCY RESPONSE
# ==========================================
def plot_filter_response(fs):
    fir_coeff = firwin(101, [650, 1600], pass_zero=False, fs=fs)
    iir_coeff = butter(5, [650, 1600], btype='bandpass', fs=fs, output='sos')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Filter Frequency Response", fontsize=16)

    f_fir, h_fir = freqz(fir_coeff, worN=2048, fs=fs)
    axes[0].plot(f_fir, 20 * np.log10(np.abs(h_fir) + 1e-12))
    axes[0].set_title("FIR Filter Frequency Response")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True)

    f_iir, h_iir = sosfreqz(iir_coeff, worN=2048, fs=fs)
    axes[1].plot(f_iir, 20 * np.log10(np.abs(h_iir) + 1e-12))
    axes[1].set_title("IIR Filter Frequency Response")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])


# ==========================================
# ANALYZE SIGNAL
# ==========================================
def analyze(original, add_noise=True):
    if original is None or len(original) == 0:
        print("No signal to analyze.")
        return

    original = np.asarray(original, dtype=float)

    if add_noise:
        noise = np.random.normal(0, 0.025, len(original))
        noisy = original + noise
    else:
        noisy = original.copy()

    fir, iir = apply_filters(noisy)

    fir_digits = decode_signal(fir)
    iir_digits = decode_signal(iir)

    print("\n========== DTMF RESULTS ==========")
    print("FIR detected digits:", fir_digits)
    print("IIR detected digits:", iir_digits)
    print("==================================")

    save_wav("noisy.wav", noisy)
    save_wav("fir_filtered.wav", fir)
    save_wav("iir_filtered.wav", iir)

    signals = [
        (original, "Original Signal"),
        (noisy, "Noisy Signal"),
        (fir, "After FIR Filter"),
        (iir, "After IIR Filter"),
    ]

    plot_time_domain(signals, FS)
    plot_fft(signals, FS)
    plot_spectrogram(iir, FS)
    plot_filter_response(FS)
    plt.show()