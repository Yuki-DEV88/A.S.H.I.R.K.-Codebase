# A.S.H.I.R.K. serial logger: type commands to the ESP32 and save everything it prints.
# Setup (once):  pip install pyserial
# Usage:         python log_serial.py COM5 step200
#                (COM5 = your ESP32's port, step200 = a label for this test)
# IMPORTANT: close the Arduino Serial Monitor first. Only one program can use the port.
#
# Type commands and press Enter, for example:  m 0   a 200   w   h
# Every line from the ESP32 is saved as:  pc_time_seconds,line
# Your own commands are saved as comment lines starting with #, so you can see when you changed something.
# Press Ctrl+C to stop. The file is saved in the same folder as this script.

import sys, time, threading
import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM6"
label = sys.argv[2] if len(sys.argv) > 2 else "log"
out_name = time.strftime(f"{label}_%Y%m%d_%H%M%S.csv")

ser = serial.Serial(port, 115200, timeout=0.2)
time.sleep(2)                      # the ESP32 restarts when the port opens
f = open(out_name, "w", newline="")
lock = threading.Lock()
t0 = time.time()
print(f"Logging to {out_name}. Type commands + Enter (m 128, a 200, w, h). Ctrl+C to stop.")

def sender():
    while True:
        try:
            line = input()
        except EOFError:
            return
        ser.write((line + "\n").encode())
        with lock:
            f.write(f"{time.time() - t0:.3f},# command: {line}\n")
            f.flush()

threading.Thread(target=sender, daemon=True).start()

try:
    while True:
        raw = ser.readline().decode(errors="ignore").strip()
        if raw:
            print(raw)
            with lock:
                f.write(f"{time.time() - t0:.3f},{raw}\n")
                f.flush()
except KeyboardInterrupt:
    pass
finally:
    f.close()
    ser.close()
    print("Saved", out_name)