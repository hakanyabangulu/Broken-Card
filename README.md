# Broken Identity Card

Deep learning-based system for detecting and segmenting damaged regions on identity cards. The project uses U-Net architectures with different pretrained backbones and compares their segmentation performance.

> **Important:** This project is for research and educational purposes only. Do not use it to process real identity cards without explicit permission. Personal, restricted, unlicensed, or otherwise unlawful data must not be committed to this repository.

## Features

- Image augmentation for broken and non-broken identity card samples
- Binary damage segmentation with U-Net
- Multiple encoder options:
  - EfficientNet-B4
  - ResNet-34
  - MobileNetV3-Large
- Model evaluation with IoU, precision, recall, and F1 score
- ONNX export and ONNX-based evaluation
- Threshold calibration and model comparison utilities

## Project structure

```text
0-Augmentation/   Dataset augmentation scripts
1-Models/         Trained model weights and exported models
2-Train_Codes/    U-Net training scripts and model definitions
3-Test_Codes/     Testing, evaluation, calibration, and ONNX export
6-Version-2/      Alternative model version and checkpoints
7-Resnet34_Model/ ResNet-34 ONNX evaluation
```

## Dataset format

The training scripts expect a dataset with the following structure:

```text
augmented_dataset_v2/
├── broken/
│   ├── images/*.jpg
│   └── masks/*.png
└── not_broken/
    ├── images/*.jpg
    └── masks/*.png
```

Datasets are intentionally excluded from Git. Before running the scripts, update the hard-coded `DATASET_ROOT` and output paths for your local environment.

## Installation

Python 3.10+ is recommended. Install the required packages with:

```bash
pip install torch torchvision opencv-python numpy tqdm onnx onnxruntime
```

For GPU training, install the CUDA-compatible PyTorch build recommended by [PyTorch](https://pytorch.org/get-started/locally/).

## Usage

### 1. Create augmented data

```bash
python 0-Augmentation/Augmentation_v2.py --target 1000
```

### 2. Train a model

Run the commands from the relevant directory so local imports resolve correctly:

```bash
cd 2-Train_Codes

# ResNet-34 or MobileNetV3-Large U-Net
python train_bockbone.py --model resnet34
python train_bockbone.py --model mobilenet

# EfficientNet-B4 U-Net
python U-Net_Efficient.py
```

### 3. Evaluate models

```bash
cd 3-Test_Codes

python General_test.py --model resnet34
python General_test.py --model mobilenet
python General_test.py --model efficientnet
python General_test.py --compare
```

### 4. Export to ONNX

```bash
python export_onnx.py
```

## Notes

- The default scripts use CUDA when it is available and otherwise fall back to CPU.
- Model weights, datasets, generated results, and other binary artifacts are ignored by `.gitignore`.
- The repository currently contains research code and is not presented as a certified identity-document security or verification system.

## License

No license has been specified yet. Add a license before accepting external contributions or allowing reuse.
