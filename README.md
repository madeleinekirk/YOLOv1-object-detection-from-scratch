# YOLOv1 from Scratch in PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/madeleinekirk/YOLOv1-object-detection-from-scratch/blob/main/yolov1_from_scratch_coco.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A from-scratch PyTorch re-implementation of **YOLOv1** ([Redmon et al., *You Only Look Once*, CVPR 2016](https://arxiv.org/abs/1506.02640)): the full 24-conv + 2-FC detection network, YOLO grid target encoding, and the multi-part sum-squared-error loss with "responsible box" assignment by IoU. No detection libraries or pretrained weights are used. Everything from the COCO-to-YOLO target encoder to the loss is written by hand.

The model is trained on a 10-class subset of MS COCO on a single free Colab T4 GPU.

## Highlights

- **Full YOLOv1 architecture** (24 convolutional layers, 4 max-pool layers, 2 fully connected layers, Leaky ReLU 0.1), about **270M parameters**, output tensor `7 × 7 × (5·2 + 10)`.
- **Custom COCO data pipeline:** filters COCO val2017 to images containing the 10 selected classes, resizes to 448×448, rescales boxes, and encodes each object into the grid cell that contains its centre.
- **YOLOv1 loss implemented from the paper:** box-centre and √width/√height localisation error (λ<sub>coord</sub> = 5), IoU-targeted confidence loss with down-weighted empty cells (λ<sub>noobj</sub> = 0.5), and class loss on object cells only. The predictor with the higher IoU against the ground truth is made "responsible" for each object.
- **Training loop** with SGD (momentum 0.9, weight decay 5e-4, as in the paper), linear LR warm-up, per-epoch train/test evaluation, and checkpointing.

## Pipeline

```mermaid
flowchart LR
    A[COCO val2017<br/>5k images] --> B[Keep 10 classes<br/>2,000 images]
    B --> C[Resize 448×448<br/>ImageNet normalise]
    C --> D[Encode targets<br/>7×7×20 grid]
    D --> E[YOLOv1 CNN<br/>24 conv + 2 FC]
    E --> F[YOLOv1 loss<br/>box + conf + class]
    F --> G[SGD + warm-up<br/>15 epochs]
```

## Results

Trained for 15 epochs on 1,600 images and evaluated on a held-out 400 (random 80/20 split), batch size 20, on a Colab T4.

<p align="center"><img src="assets/training_loss.png" width="680" alt="Train and test loss over 15 epochs"></p>

| | Epoch 1 | Epoch 15 | Change |
|---|---:|---:|---:|
| Train loss | 23.14 | **7.58** | −67% |
| Test loss  | 23.99 | **7.94** | −67% |

- Loss fell steadily once the 5-epoch warm-up ended and train and test loss stayed within about 0.4 of each other, so there is no sign of overfitting at this scale.
- The curve flattens after about epoch 11, which suggests the very low learning rate (2.5e-5), needed to keep a from-scratch 270M-parameter model stable on 1,600 images, limits further progress.
- This is far from the paper's 63.4 mAP on PASCAL VOC, which relied on ImageNet pretraining, 135 epochs, and data augmentation. The goal here was a faithful, working implementation of the method rather than competitive accuracy.

## Repository contents

| Path | Description |
|---|---|
| `yolov1_from_scratch_coco.ipynb` | End-to-end notebook: data download, target encoding, model, loss, training, and a demo cell that draws predicted boxes. Outputs from the original run are kept. |
| `assets/` | Figures used in this README. |
| `requirements.txt` | Packages for running locally (Colab already has most of them). |

## Run it

**Colab (recommended):** click the badge above, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. The notebook downloads COCO val2017 (~1 GB) and training takes about 15–30 minutes.

**Locally (CUDA GPU recommended):**

```bash
git clone https://github.com/madeleinekirk/YOLOv1-object-detection-from-scratch.git
cd YOLOv1-object-detection-from-scratch
pip install -r requirements.txt
jupyter notebook yolov1_from_scratch_coco.ipynb
```

The data path is set to `/content/data/coco` (Colab). Change `DATA_DIR` in the dataset cell to run somewhere else. Note that `turn_checkpoints_on = True` in the first cell saves a ~2 GB checkpoint every 5 epochs, so set it to `False` if disk space is limited.

## Known issues and limitations

- **The accuracy metric is mis-indexed.** The model output is laid out as `[box1 (5), box2 (5), class scores (10)]`, but the train/validate accuracy reads class scores from `[..., :C]` (the box slots) and the object mask from `labels[..., C]` (the first class slot). The printed per-epoch accuracy, which is near 0, is therefore not a real classification accuracy and is not reported above. The demo cell has the same slot swap and also draws box centres as top-left corners, so its overlay does not show the model's real detections.
- No mAP or non-max suppression yet; evaluation is loss only.
- No ImageNet pretraining or data augmentation, and the dropout layer from the paper is commented out.
- Only COCO val2017 is used (split 80/20), with an unseeded random split, so re-runs will differ slightly.
- COCO is used instead of PASCAL VOC because the VOC download mirror was unavailable during the project.

## Next steps

- Fix the accuracy and demo-cell indexing, then add confidence thresholding and non-max suppression.
- Report mAP@0.5 with `pycocotools`.
- Train on COCO train2017 with a pretrained backbone and the paper's augmentation.

## Credits

Built as a team final project for COMP 6130 (Data Mining) at Auburn University, Fall 2025, by **Claire Justis, Madeleine Kirk, and Caroline Kent**.

Based on J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016. Data: [MS COCO 2017](https://cocodataset.org/), whose annotations are licensed CC BY 4.0. Images are not redistributed in this repository; the notebook downloads them from the official COCO servers.

## License

Code is released under the [MIT License](LICENSE).
