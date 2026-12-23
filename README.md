# Image Colorization with Pix2Pix

This project is a PyTorch implementation of a conditional GAN that converts grayscale images into color images. It uses a U-Net generator and a PatchGAN discriminator, trained on paired grayscale and RGB images.

The model operates on 256×256 pixel images. The generator learns to produce a plausible RGB image from a grayscale input, while the discriminator learns to distinguish real RGB/grayscale pairs from generated pairs.

## Features

- U-Net generator with skip connections
- PatchGAN discriminator
- Pix2Pix adversarial and L1 losses
- Automatic mixed precision on CUDA
- Training, validation, testing, resume, and checkpoint support
- Epoch-by-epoch sample images and training metrics
- Single-image inference

## Project Structure

```text
.
├── checkpoints/
│   ├── best_checkpoint.pth
│   └── last_checkpoint.pth
├── colorization/
│   ├── dataset.py
│   ├── inference_utils.py
│   ├── models.py
│   └── utils.py
├── outputs/
│   ├── samples/
│   ├── test_results/
│   └── training_metrics.csv
├── config.py
├── predict.py
├── train.py
└── README.md
```

## Model Architecture

### Generator

The generator is an eight-level U-Net:

- Input: 1-channel grayscale image
- Output: 3-channel RGB image
- Encoder: convolutional downsampling blocks
- Decoder: transposed-convolutional upsampling blocks
- Skip connections: preserve spatial details from the encoder
- Final activation: `Tanh`, producing values in the range `[-1, 1]`

### Discriminator

The PatchGAN discriminator receives the grayscale image concatenated with an RGB image:

- Input: 4 channels (1 grayscale + 3 RGB)
- Output: a grid of patch-level real/fake logits
- Loss: `BCEWithLogitsLoss`

This encourages the model to produce plausible local image details rather than judging only a whole image at once.

## Loss Function

The generator loss combines:

- Adversarial loss: teaches the generator to fool the discriminator
- L1 loss: teaches it to remain close to the target color image

```text
generator_loss = adversarial_loss + 100 * l1_loss
```

The discriminator is trained to identify real grayscale/RGB pairs as real and generated pairs as fake.

## Dataset Format

Place paired images under these directories:

```text
data/
├── train_black/       # Grayscale training images
├── train_color/       # Corresponding RGB training images
├── test_black/        # Grayscale test images
└── test_color/        # Corresponding RGB test images
```

The relative path and filename must match between each grayscale and RGB pair. For example:

```text
train_black/photo001.jpg
train_color/photo001.jpg
```

Supported image formats are JPG, JPEG, PNG, BMP, and WebP.

Training images are resized, optionally randomly cropped and flipped, then normalized to `[-1, 1]`. Validation and test images are center-cropped.

## Requirements

Install Python dependencies such as:

```bash
pip install torch torchvision pillow numpy tqdm
```

CUDA is optional. Training and inference automatically use CUDA when it is available.

## Training

Start or resume training:

```bash
python train.py
```

The script:

1. Creates checkpoint and output directories.
2. Loads paired training images.
3. Uses 10% of the training data for validation.
4. Trains through epoch 315 by default.
5. Resumes automatically from `checkpoints/last_checkpoint.pth` when present.
6. Saves improved validation checkpoints to `checkpoints/best_checkpoint.pth`.
7. Generates test comparisons after training.

Training settings are defined in [`config.py`](config.py). Important values include:

| Setting | Default |
|---|---:|
| Image size | 256 |
| Batch size | 8 |
| Epochs | 315 |
| Base channels | 64 |
| Learning rate | 0.0002 |
| L1 weight | 100 |
| Validation fraction | 10% |
| Random seed | 42 |

### Fine-Tune the Highest-Loss Images

To resume from the latest checkpoint and fine-tune on the 2,000 highest-L1-loss pairs listed in `outputs/training_results/per_image_l1.csv` for 100 additional epochs:

```bash
python train.py --top-loss-count 2000 --epochs 100
```

The CSV is ranked by its `l1_loss` column, so the largest losses are selected. The selected 2,000 pairs are split using the configured validation fraction: by default, 1,800 train the model and 200 are held out for validation. The run resumes from `checkpoints/last_checkpoint.pth` initially; later runs resume from the fine-tuning checkpoint. Original checkpoints and metrics are kept unchanged.

Fine-tuned checkpoints are saved to `checkpoints/top2000_finetune_last.pth` and `checkpoints/top2000_finetune_best.pth`. Results, metrics, and the selected filename/rank manifest are saved under `outputs/top2000_finetune/`. To use the fine-tuned latest model for inference:

```bash
python predict.py --input path/to/grayscale.jpg --checkpoint checkpoints/top2000_finetune_last.pth
```

## Single-Image Inference

Colorize an image with the default checkpoint:

```bash
python predict.py --input path/to/grayscale.jpg --output outputs/prediction.png
```

If `--output` is omitted, the result is written to `outputs/prediction.png`.

The input is converted to grayscale, resized and center-cropped to 256×256, normalized, passed through the generator, and saved as an RGB PNG.

## Testing

Run the model against the paired test dataset:

```bash
python predict.py --test
```

Testing uses `data/test_black` and `data/test_color`. By default, it selects `checkpoints/best_checkpoint.pth` when available, otherwise `checkpoints/last_checkpoint.pth`.

To test with a specific checkpoint:

```bash
python predict.py --test --checkpoint checkpoints/last_checkpoint.pth
```

The test command generates a grayscale/generated/target comparison image for every matched test pair in `outputs/test_results/`. It also writes the test count and average L1 loss to `outputs/test_results/test_metrics.csv`.

## Outputs

- `checkpoints/last_checkpoint.pth`: latest resumable training state
- `checkpoints/best_checkpoint.pth`: checkpoint with the lowest observed validation L1 loss
- `outputs/samples/`: grayscale/generated/target comparisons during training
- `outputs/test_results/`: final test-set comparisons
- `outputs/training_metrics.csv`: generator, discriminator, L1, validation, and learning-rate history

The training log contains one row per completed epoch.

```bash
.venv-inference/bin/python train.py --top-loss-count 2000 --epochs 100
```