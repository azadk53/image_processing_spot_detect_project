from ultralytics import YOLO

base = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project"
model = YOLO(base + "/best.pt")

results = model.predict(base + "/dataset/images/val", imgsz=1280, conf=0.25,
                        save=True, project=base, name="predictions",
                        show_labels=False, line_width=1)

for r in results:
    print(r.path, "->", len(r.boxes), "spots found")