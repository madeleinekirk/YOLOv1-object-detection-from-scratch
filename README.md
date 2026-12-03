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

Trained for 15 epochs on 1,600 images and evaluated on a held-out 400 (seeded 80/20 split), batch size 20, on a free Colab T4.

<p align="center"><img src="assets/training_curves.png" width="900" alt="Train and test loss and classification accuracy over 15 epochs"></p>

| | Epoch 1 | Epoch 15 |
|---|---:|---:|
| Train loss | 23.21 | **7.58** |
| Test loss | 24.63 | **8.00** |
| Train class accuracy | 9.3% | **71.0%** |
| Test class accuracy | 8.6% | **71.9%** |

*Class accuracy = share of ground-truth object cells where the predicted class is correct.*

- Loss fell by about two-thirds and accuracy rose from roughly chance level (10 classes) to about 72% once the learning-rate warm-up ended. Train and test curves track each other closely, so there is no sign of overfitting at this scale.
- **Read the accuracy with care.** Most objects in this subset are people, and test accuracy sat at exactly 71.94% for the last three epochs. That pattern is consistent with the model having learned to predict "person" for most object cells, so per-class accuracy and a majority-class baseline are the next things to measure.
- Both curves flatten after about epoch 11, which suggests the very low learning rate (2.5e-5), needed to keep a from-scratch 270M-parameter model stable on 1,600 images, limits further progress.

### Example detection

<p align="center"><img src="assets/detection_example.png" width="440" alt="Predicted person boxes in red over the ground-truth box in green on a held-out image"></p>

The first image of a shuffled test batch. The red boxes are the model's top predictions after non-max suppression and the dashed green box is the ground truth. The boxes land on the person, but confidence is still low (best class-specific score 0.095, below the 0.2 display threshold, so the demo falls back to the top 3 boxes).

For context, the paper reports 63.4 mAP on PASCAL VOC using ImageNet pretraining, 135 epochs, and data augmentation. The goal here was a faithful, working implementation of the method rather than competitive accuracy.

## Repository contents

| Path | Description |
|---|---|
| `yolov1_from_scratch_coco.ipynb` | End-to-end notebook: data download, target encoding, model, loss, training, and a demo cell that draws predicted boxes (with confidence filtering and NMS) against the ground truth. |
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

The data path is set to `/content/data/coco` (Colab). Change `DATA_DIR` in the dataset cell to run somewhere else. Set `turn_checkpoints_on = True` in the first cell to save a checkpoint every 5 epochs (about 2 GB each).

## Known issues and limitations

- **Fixed after submission:** the original accuracy metric read class scores from the box slots of the `[box1 (5), box2 (5), classes (10)]` output and used a class slot as the object mask, so it reported about 0% regardless of the model. The demo cell had the same slot swap and drew box centres as corners. Both are fixed: accuracy is now the share of ground-truth object cells whose predicted class is correct, and the demo scores boxes by confidence × class score, applies non-max suppression, and overlays the ground truth.
- No mAP yet; evaluation is loss plus per-cell classification accuracy, without a per-class breakdown.
- Detection confidence is still low after 15 epochs, so few boxes pass a standard score threshold.
- No ImageNet pretraining or data augmentation, and the dropout layer from the paper is commented out.
- Only COCO val2017 is used, split 80/20 with a fixed seed (42). GPU training is still not bit-for-bit deterministic.
- COCO is used instead of PASCAL VOC because the VOC download mirror was unavailable during the project.

## Next steps

- Add per-class accuracy and a majority-class baseline.
- Report mAP@0.5 with `pycocotools`.
- Train on COCO train2017 with a pretrained backbone and the paper's augmentation.

## Credits

Built as a team final project for COMP 6130 (Data Mining) at Auburn University, Fall 2025, by **Claire Justis, Madeleine Kirk, and Caroline Kent**.

Based on J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016. Data: [MS COCO 2017](https://cocodataset.org/), whose annotations are licensed CC BY 4.0. Images are not redistributed in this repository; the notebook downloads them from the official COCO servers.

## License

Code is released under the [MIT License](LICENSE).
