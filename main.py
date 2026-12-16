import time
import serial
from config import SERIAL_PORT, SERIAL_BAUD
from generator import generate_signal
from audio_io import record_audio
from analysis import analyze


def read_serial_line(port=SERIAL_PORT, baudrate=SERIAL_BAUD, timeout=2.0):
    try:
        with serial.Serial(port=port, baudrate=baudrate, timeout=timeout) as ser:
            time.sleep(1.5)
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            print("Received from Serial:", raw if raw else "<empty>")
            return raw
    except Exception as error:
        print("Serial error:", error)
        return None


# ==========================================
# MAIN MENU (WITH SERIAL)
# ==========================================
def main():
    while True:
        print("\n================================")
        print("     DTMF SYSTEM (WITH SERIAL)")
        print("================================")
        print("1. Generate DTMF Signal")
        print("2. Record from Microphone")
        print("3. Read from Arduino Serial & Record Audio")
        print("4. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            digits = input("\nEnter DTMF digits (any length): ").strip()
            digits = digits.replace(" ", "").replace("-", "")
            signal = generate_signal(digits)
            if signal is not None:
                analyze(signal, add_noise=True)

        elif choice == "2":
            signal = record_audio()
            if signal is not None:
                analyze(signal, add_noise=False)

        elif choice == "3":
            read_serial_line()
            signal = record_audio()
            if signal is not None:
                analyze(signal, add_noise=False)

        elif choice == "4":
            print("Program closed.")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()