# A.S.H.I.R.K. laptop listener
#   ESP32 button press -> "SCAN" over USB serial -> this script gets an image, runs OpenCV + the model,
#   and sends back one line, for example:  R,ABNORMAL,3,5   (status, cells flagged, cells found)
#
# Setup (once):  pip install pyserial opencv-python numpy torch torchvision
# Put these in one folder: listener.py, cell_pipeline.py, ashirk_resnet18_best.pth
# Close the Arduino Serial Monitor and log_serial.py first: only one program can use the COM port.
#
# Ways to run it (COM5 = your ESP32's port):
#   A) Single-cell dataset images from a folder (easiest, no camera, e.g. your held-out demo images):
#        python listener.py --port COM5 --folder samples_test_only/ALL --single
#   B) Whole-field images from a folder (e.g. BCCD JPEGImages): detection + classification on each SCAN:
#        python listener.py --port COM5 --folder "BCCD_Dataset-master/BCCD/JPEGImages"
#   C) Live camera (webcam, or a phone-as-webcam app that shows up as a camera):
#        python listener.py --port COM5 --camera 0              (full-field image with many cells)
#        python listener.py --port COM5 --camera 0 --single     (a printed or on-screen single cell that fills the frame)
#
# Honest labelling for the defense: say which image source each demo used. The 50 percent rule that turns
# per-cell results into one status is a demo choice, not a validated one.

import argparse, glob, os, time
import cv2
import serial
from cell_pipeline import Classifier, process_image, summarize, annotate

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--model", default="ashirk_resnet18_best.pth")
ap.add_argument("--camera", type=int, default=None, help="camera index (0 = built-in webcam)")
ap.add_argument("--folder", default=None, help="folder of images, used one per SCAN in order")
ap.add_argument("--single", action="store_true", help="each image is ONE cell: skip detection")
ap.add_argument("--out", default="scans")
args = ap.parse_args()
assert (args.camera is None) != (args.folder is None), "Give exactly one of --camera or --folder"

os.makedirs(args.out, exist_ok=True)
clf = Classifier(args.model)
print("Model loaded.")

cap, files, idx = None, [], 0
if args.camera is not None:
    cap = cv2.VideoCapture(args.camera)
    assert cap.isOpened(), "Could not open the camera. Try another index (1, 2) or close other apps using it."
else:
    files = sorted(f for e in ("bmp", "png", "jpg", "jpeg") for f in glob.glob(os.path.join(args.folder, f"*.{e}")))
    assert files, "No images found in that folder."


def get_image():
    global idx
    if cap is not None:
        for _ in range(5):                      # let auto-exposure settle
            cap.read()
        ok, frame = cap.read()
        assert ok, "Camera returned no frame"
        return frame, "camera"
    path = files[idx % len(files)]
    idx += 1
    img = cv2.imread(path)
    assert img is not None, f"Could not read {path}"
    return img, os.path.basename(path)


with serial.Serial(args.port, 115200, timeout=0.5) as ser:
    time.sleep(2)                               # the ESP32 restarts when the port opens
    print("Listening for SCAN from the ESP32. Ctrl+C to stop.")
    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if line != "SCAN":
                continue
            try:
                img, source = get_image()
                result, _ = process_image(img, clf, args.single)
                status, flagged, total = summarize(result)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(args.out, f"{stamp}_{status}.jpg"), annotate(img, result))
                print(f"SCAN -> {source}: {status} ({flagged}/{total} cells flagged) "
                      f"sharp {result['sharpness']:.0f} bright {result['brightness']:.0f}")
            except Exception as e:                  # never leave the ESP32 waiting
                print("Error:", e)
                status, flagged, total = "ERROR", 0, 0
            ser.write(f"R,{status},{flagged},{total}\n".encode())
    except KeyboardInterrupt:
        pass
if cap is not None:
    cap.release()