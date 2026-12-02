import os
from ultralytics import YOLO

base = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project"
model = YOLO(base + "/best.pt")
results = model.predict(base + "/dataset/images/val", imgsz=1280, conf=0.25, verbose=False)

for r in results:
    name = os.path.splitext(os.path.basename(r.path))[0]
    with open(f"{base}/dataset/labels/val/{name}.txt") as f:
        true = len([line for line in f if line.strip()])
    found = len(r.boxes)
    flag = "" if found == true else "   <-- check this one"
    print(f"{name}: true {true}, found {found}{flag}")