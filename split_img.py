import glob, os, random, shutil

base = "C:/Users/mista/OneDrive/Desktop/image_processing_spot_detect_project"
images = sorted(glob.glob(base + "/imgdata/*"))

random.seed(0)              # same shuffle every time you run it
random.shuffle(images)

n_train = int(len(images) * 0.8)
splits = {"train": images[:n_train], "val": images[n_train:]}
#print(splits)
for split, files in splits.items():
    os.makedirs(f"{base}/dataset/images/{split}", exist_ok=True)
    os.makedirs(f"{base}/dataset/labels/{split}", exist_ok=True)
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        shutil.copy(path, f"{base}/dataset/images/{split}/")
        shutil.copy(f"{base}/labels/{name}.txt", f"{base}/dataset/labels/{split}/")
    print(split, len(files), "images")