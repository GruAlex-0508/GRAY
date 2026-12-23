import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image
from torch.utils.data import DataLoader

import config
from colorization.dataset import ColorizationDataset
from colorization.models import UNetGenerator
from colorization.inference_utils import generate_test_results


def colorize_image(
    image_path,
    output_path,
    checkpoint_path,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    generator = UNetGenerator(
        base_channels=config.BASE_CHANNELS,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    image = Image.open(image_path).convert("L")

    image = TF.resize(
        image,
        config.IMAGE_SIZE,
        interpolation=InterpolationMode.BICUBIC,
    )
    image = TF.center_crop(
        image,
        [config.IMAGE_SIZE, config.IMAGE_SIZE],
    )

    tensor = TF.to_tensor(image)

    tensor = TF.normalize(
        tensor,
        mean=[0.5],
        std=[0.5],
    )

    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        generated = generator(tensor)

    generated = (generated.clamp(-1, 1) + 1) / 2

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_image(generated, output_path)

    print(f"Saved colorized image to: {output_path}")


@torch.no_grad()
def evaluate_model(
    checkpoint_path,
    output_dir,
    grayscale_dir,
    color_dir,
    dataset_name,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = ColorizationDataset(
        grayscale_dir,
        color_dir,
        image_size=config.IMAGE_SIZE,
        augment=False,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    generator = UNetGenerator(
        base_channels=config.BASE_CHANNELS,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    average_l1 = generate_test_results(
        generator,
        data_loader,
        device,
        output_dir,
    )

    metrics_path = Path(output_dir) / f"{dataset_name}_metrics.csv"
    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["checkpoint", "images", "average_l1"])
        writer.writerow([
            str(checkpoint_path),
            len(dataset),
            f"{average_l1:.6f}",
        ])

    print(f"Saved {dataset_name} metrics to: {metrics_path}")

    return average_l1


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=str)

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/prediction.png",
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Evaluate the model using data/test_black and data/test_color.",
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Evaluate the model using the configured training image pairs.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint to use. Testing defaults to best_checkpoint.pth.",
    )

    args = parser.parse_args()

    if args.test and args.train:
        parser.error("--test and --train cannot be used together")

    if args.test or args.train:
        checkpoint_path = args.checkpoint
        if checkpoint_path is None:
            checkpoint_path = (
                config.BEST_CHECKPOINT_PATH
                if config.BEST_CHECKPOINT_PATH.exists()
                else config.CHECKPOINT_PATH
            )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        if args.train:
            evaluate_model(
                checkpoint_path,
                config.TRAIN_RESULTS_DIR,
                config.TRAIN_BLACK_DIR,
                config.TRAIN_COLOR_DIR,
                "training",
            )
        else:
            evaluate_model(
                checkpoint_path,
                config.TEST_RESULTS_DIR,
                config.TEST_BLACK_DIR,
                config.TEST_COLOR_DIR,
                "test",
            )
        return

    if not args.input:
        parser.error(
            "provide --input for single-image inference, or use --train/--test"
        )

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = config.CHECKPOINT_PATH

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    colorize_image(
        args.input,
        args.output,
        checkpoint_path,
    )


if __name__ == "__main__":
    main()