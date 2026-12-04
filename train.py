from ultralytics import YOLO

# Load a model
model = YOLO(r"model\yolo26n.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="VOC.yaml", epochs=100, imgsz=640)
