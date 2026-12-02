import os
from ultralytics import YOLO

base = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project"
model = YOLO(base + "/best.pt")
results = model.predict(base + "/dataset/images/val", imgsz=1280, conf=0.25, verbose=False)

for r in results:
    name = os.path.splitext(os.path.basename(r.path))[0]
    if name not in ["Slide60", "Slide65", "Slide68", "Slide54"]:
        continue
    print(name)
    img = r.orig_img                                   # the image, in blue-green-red order
    for box in r.boxes:
        x, y, w, h = box.xywh[0].tolist()
        conf = float(box.conf)
        #patch = img[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4]
        #pixels = patch.reshape(-1, 3)
        #b, g, red = pixels[pixels.sum(axis=1).argmax()]   # the brightest pixel in the patch
        b, g, red = img[int(y), int(x)]
        if min(b, g, red) > 180:
            kind = "white"
        elif max(b, g, red) < 60:
            kind = "background"
        else:
            kind = "COLOURED"
        print(f"  conf {conf:.2f}  at ({int(x)}, {int(y)})  B,G,R = {b},{g},{red}  -> {kind}")