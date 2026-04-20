# CNN Module

This module contains the downstream CNN-based prediction pipeline for mutation status and molecular subtype classification.

## Main Components

- `train.py`: model training entry point
- `inference.py`: model inference and evaluation
- `training_testing.py`: training/testing split and experiment organization
- `model/`: CNN model definitions and dataset loading code
- `mutation/`: CSV files containing mutation and subtype labels
- `helper.py`: helper functions for loss and metric calculation
- `calculate_precision_recall_f1.py`: metric calculation utilities
- `resizeMRI.py`: preprocessing tool for resizing MRI `.npy` files into a fixed shape
- `result/`: result directory used in the original private/local workflow and not included in this public repository


## Data Preparation

Before training, MRI `.npy` files should be normalized into a consistent input shape.

In the original workflow, `resizeMRI.py` was used to convert irregular MRI `.npy` files into a unified format suitable for CNN training.

## Training

To train the CNN model, run:

```bash
python main_code/CNN/train.py
```

Please check and update the path and parameter settings before running.

## Inference

To evaluate the trained model, run:

```bash
python main_code/CNN/inference.py
```

## Parameter Notes

Important parameters in the CNN workflow include:

- `train_data` / `test_data`: CSV files for training and testing
- `train_image` / `test_image`: MRI file directories for training and testing
- `gene`: target gene or subtype label used for training
- `label`: column name in the label CSV file
- `lr`: learning rate
- `result_dir`: root directory for training / inference outputs
- `weight_path`: saved model path
- `num_classes`: output dimension of the CNN model
- `subtype_mapping`: mapping dictionary for subtype classification tasks

## Technical Notes

Compared with the original baseline workflow, this module supports multi-class classification for subtype-related tasks.
