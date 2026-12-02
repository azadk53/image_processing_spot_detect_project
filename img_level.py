import cv2, glob, os

folder = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project/imgdata"
out = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project"

os.makedirs(out + "/labels", exist_ok=True)
os.makedirs(out + "/preview", exist_ok=True)

for path in glob.glob(folder + "/*"):
    img = cv2.imread(path)
    if img is None:
        continue
    H, W = img.shape[:2]

    white = img.min(axis=2)     # bright only where blue, green AND red are all bright
    _, mask = cv2.threshold(white, 180, 255, cv2.THRESH_BINARY)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)

    lines = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centres[1:]):
        bw, bh = max(w + 8, 16), max(h + 8, 16)      # pad the box, at least 16 px
        lines.append(f"0 {cx/W:.6f} {cy/H:.6f} {bw/W:.6f} {bh/H:.6f}")
        cv2.rectangle(img, (int(cx - bw/2), int(cy - bh/2)),
                           (int(cx + bw/2), int(cy + bh/2)), (0, 255, 0), 1)

    name = os.path.splitext(os.path.basename(path))[0]
    with open(f"{out}/labels/{name}.txt", "w") as f:
        f.write("\n".join(lines))
    cv2.imwrite(f"{out}/preview/{name}.png", img)
    print(name, "->", len(lines), "white spots")