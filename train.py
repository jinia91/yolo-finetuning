
from ultralytics import YOLO

# Load a model
model = YOLO('yolo11n-seg.pt')

# Train the model
results = model.train(data='data.yaml', epochs=1, imgsz=640)

print("Training finished.")
print("You can find the training results in the 'runs/detect/train' directory.")
