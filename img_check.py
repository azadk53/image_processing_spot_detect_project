import cv2, glob

folder = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project/imgdata"

for path in glob.glob(folder + "/*"):
    img = cv2.imread(path)
    if img is None:
        print(path, "-> could not be read (not an image?)")
        continue
    print(path, img.shape)   # (height, width, channels)