# White Spot Detection with YOLO26

## About the project

I made all the images for this project myself. I drew spots of different colours (white, red, blue) and shapes (dots, lines, small structures) on a black background in PowerPoint, then exported each slide as an image (PNG, 1280×720).

The goal is to find only the **white** spots and ignore the coloured ones. I used a YOLO object detector (YOLO26n, Ultralytics) for this. The labels are generated automatically, the model is trained on Google Colab's free GPU, and the predictions are checked against the labels with a few evaluation scripts.

## File structure

```
img_data/
├── imgdata/            # raw images
├── labels/             # auto-generated YOLO labels
├── preview/            # images with label boxes drawn on
├── dataset/            # train/val split
├── dataset.zip         # dataset for Colab
├── spots.yaml          # YOLO dataset config
├── best.pt             # trained model
├── predictions-2/      # prediction results
├── match_check/        # TP/FP/FN images
├── img_check.py        # check images load
├── img_level.py        # create labels (white = all channels > 180)
├── split_img.py        # 80/20 train/val split
├── white_spot_yolo_training.ipynb  # training on Colab
├── main.py             # run predictions
├── compare.py          # label count vs. prediction count
├── check_boxes.py      # pixel colour under each box
└── check_matches.py    # TP / FP / FN per image
```

## Requirements

```bash
pip install ultralytics opencv-python numpy
```

Training needs a GPU (Google Colab T4). Everything else runs on a normal laptop.

## How to use

1. Put your images in `imgdata/`.
2. Prepare the data:
   ```bash
   python img_check.py
   python img_level.py
   python split_img.py
   ```
3. Zip `dataset/`, upload it to Colab and run `white_spot_yolo_training.ipynb`. Download `best.pt` into this folder.
4. Run predictions and check them:
   ```bash
   python main.py
   python compare.py
   python check_boxes.py
   python check_matches.py --weights best.pt --images dataset/images/val --labels dataset/labels/val --imgsz 1280 --conf 0.30
   ```

