# RadiogenomicGAN

This module contains the conditional MRI generation pipeline used in this project.

## Main Components

- `main.py`: main entry point for training and testing
- `model.py`: generator and discriminator network definitions
- `params.py`: configuration for training and testing
- `sngan_train.py`: GAN training procedure
- `test.py`: model inference / MRI generation procedure
- `utils.py`: data loading, image saving, and checkpoint utility functions
- `view.py`: visualization utility for `.npy` MRI files
- `FID.py`: FID evaluation for generated MRI quality
- `Med3D/`: pretrained 3D backbone structure used for FID-related evaluation

## Data Preparation

MRI data should be preprocessed into `.npy` format before training or testing.

In the original workflow, preprocessing was performed using:

- `main_code/other_tool/MRI2NPY.py`

The processed MRI files were stored in the MRI data directory, and the corresponding feature labels were stored in `mri_data/rmi_futures.csv`.

## Training

To train the model:

1. Set the `test` option in `main.py` to `False`
2. Configure paths and parameters in `params.py`
3. Make sure `BTF_dir` and `data_dir` are correctly specified
4. Run:

```bash
python main_code/RadiogenomicGAN/main.py
```

## Testing / MRI Generation

To generate MRI data from input features:

1. Set the `test` option in `main.py` to `True`
2. Specify `test_weight_epoche`
3. Specify `test_dir`
4. Run:

```bash
python main_code/RadiogenomicGAN/main.py
```

## Parameter Notes

Important parameters include:

- `model_name`: name used when saving model outputs
- `logs`: experiment folder name
- `test`: controls whether the pipeline runs in training mode or testing mode
- `data_dir`: directory of MRI `.npy` files
- `BTF_dir`: feature CSV corresponding to MRI data
- `test_dir`: feature CSV used for MRI generation during inference
- `test_weight_epoche`: checkpoint epoch used during testing
- `output_dir`: root directory for saving outputs

## Technical Notes

This module is based on SNGAN for more stable training under limited sample settings.

A tuned training strategy was used in the original experiments to better adapt the model to small-sample learning.

