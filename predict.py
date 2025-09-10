
from ultralytics import YOLO
import os

# --- Configuration ---
# Path to the directory containing test images
# test_image_dir = "/Users/wonjin-choi/yolo-detection-train/docu/valid/images"
test_image_dir = "/Users/wonjin-choi/yolo-detection-train/test"

# Path to your trained model weights
trained_model_path = "/Users/wonjin-choi/yolo-detection-train/runs/segment/train-30epoch-edit/best.pt"
# trained_model_path = "/Users/wonjin-choi/yolo-detection-train/runs/detect/train-30epoch/best.pt"

# Get the first 5 image files from the test directory
image_files = []
if os.path.exists(test_image_dir):
    image_files = [os.path.join(test_image_dir, f) for f in os.listdir(test_image_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))][:5]

if not image_files:
    print(f"No images found in {test_image_dir}. Please add some test images.")
else:
    # --- Prediction ---
    print("Running prediction with the pre-trained model (yolo11n-seg.pt)...")
    # 1. Load pre-trained model and predict
    pretrained_model = YOLO('yolo11n-seg.pt')
    pretrained_model.predict(image_files, save=True, project='runs/detect', name='predict_pretrained', exist_ok=True)

    print("\nRunning prediction with your trained model...")
    # 2. Load your trained model and predict
    trained_model = YOLO(trained_model_path)
    trained_model.predict(image_files, save=True, project='runs/detect', name='predict_trained', exist_ok=True, conf=0.1)

    print("\nComparison complete.")
    print(f"Pre-trained model results are saved in: runs/detect/predict_pretrained")
    print(f"Your trained model results are saved in: runs/detect/predict_trained")

