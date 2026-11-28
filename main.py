# A.S.H.I.R.K. laptop inference
# Setup (once):  pip install torch torchvision pillow pyserial
#
# Examples:
#   python infer.py cell.bmp
#   python infer.py cell.bmp --port COM5          (also sends the result to the ESP32)
#   python infer.py my_cells_folder/              (classifies every image in the folder)
#
# NOTE: this classifies SINGLE-CELL images like the training data. For full microscope
# images, the OpenCV step must first detect and crop each cell.

import argparse, glob, os
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

p = argparse.ArgumentParser()
p.add_argument("path", help="image file or folder of images")
p.add_argument("--model", default="ashirk_resnet18_best.pth")
p.add_argument("--threshold", type=float, default=0.50, help="abnormal if probability >= this (0.50 = plain default)")
p.add_argument("--port", default=None, help="ESP32 serial port, e.g. COM5 or /dev/ttyUSB0")
args = p.parse_args()

# Load model (same architecture as training)
ckpt = torch.load(args.model, map_location="cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(ckpt["state_dict"])
model.eval()
print(f"Model loaded. Threshold in use: {args.threshold:.2f} (threshold saved in file: {ckpt.get('threshold', 'n/a')})")

tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def classify(path):
    x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        prob_abnormal = torch.softmax(model(x), 1)[0, 1].item()
    return prob_abnormal

# Collect images
if os.path.isdir(args.path):
    files = sorted(f for e in ("bmp", "png", "jpg", "jpeg") for f in glob.glob(os.path.join(args.path, f"*.{e}")))
else:
    files = [args.path]
assert files, "No images found."

n_abn = 0
for f in files:
    prob = classify(f)
    abnormal = prob >= args.threshold
    n_abn += abnormal
    print(f"{os.path.basename(f)}: {'ABNORMAL' if abnormal else 'NORMAL'} (abnormal probability {prob:.2f})")

# Overall result (for a folder of cells from one slide, use the share of flagged cells)
share = n_abn / len(files)
overall = "ABNORMAL" if share >= 0.5 else "NORMAL"
print(f"\nCells checked: {len(files)} | flagged abnormal: {n_abn} ({share:.0%})")

# Optional: send to the ESP32 as one text line, e.g. "ABNORMAL,0.73"
if args.port:
    import serial, time
    with serial.Serial(args.port, 115200, timeout=2) as s:
        time.sleep(2)  # ESP32 may reset when the port opens
        s.write(f"{overall},{share:.2f}\n".encode())
    print("Sent to ESP32:", overall, f"{share:.2f}")