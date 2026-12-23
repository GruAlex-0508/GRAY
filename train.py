import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import config

from colorization.dataset import ColorizationDataset
from colorization.models import (
    UNetGenerator,
    PatchGANDiscriminator,
)
from colorization.utils import (
    save_checkpoint,
    load_checkpoint,
    save_comparison,
)
from colorization.inference_utils import generate_test_results


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_directories(extra_directories=()):
    for directory in [
        config.CHECKPOINT_DIR,
        config.SAMPLES_DIR,
        config.TEST_RESULTS_DIR,
        *extra_directories,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_top_loss_filenames(csv_path, count):
    with open(csv_path, newline="") as file:
        reader = csv.DictReader(file)
        if not {"filename", "l1_loss"}.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{csv_path} must contain filename and l1_loss columns."
            )
        rows = list(reader)

    if len(rows) < count:
        raise ValueError(
            f"Requested {count} images, but {csv_path} contains only "
            f"{len(rows)} scored images."
        )

    for row in rows:
        try:
            loss = float(row["l1_loss"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid l1_loss for {row.get('filename')!r} in {csv_path}."
            ) from error
        if not math.isfinite(loss):
            raise ValueError(
                f"Non-finite l1_loss for {row.get('filename')!r} in {csv_path}."
            )

    rows.sort(key=lambda row: float(row["l1_loss"]), reverse=True)
    selected_rows = rows[:count]
    filenames = [row["filename"] for row in selected_rows]
    if len(set(filenames)) != count:
        raise ValueError(
            f"{csv_path} does not contain {count} unique filenames "
            "among the highest-loss images."
        )

    return selected_rows, set(filenames)


@torch.no_grad()
def evaluate_l1(generator, data_loader, criterion_l1, device):
    generator.eval()
    total_l1 = 0.0
    total_batches = 0

    for batch in data_loader:
        grayscale = batch["grayscale"].to(device, non_blocking=True)
        target = batch["color"].to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda" and config.USE_AMP,
        ):
            generated = generator(grayscale)
            loss = criterion_l1(generated, target)

        total_l1 += loss.item()
        total_batches += 1

    return total_l1 / max(total_batches, 1)


def train_one_epoch(
    generator,
    discriminator,
    train_loader,
    optimizer_g,
    optimizer_d,
    criterion_gan,
    criterion_l1,
    scaler,
    device,
    use_amp,
    epoch,
):
    generator.train()
    discriminator.train()

    total_g_loss = 0.0
    total_d_loss = 0.0
    total_l1_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}",
    )

    last_grayscale = None
    last_generated = None
    last_target = None

    for batch in progress:
        grayscale = batch["grayscale"].to(
            device,
            non_blocking=True,
        )

        target = batch["color"].to(
            device,
            non_blocking=True,
        )

        # -----------------------------
        # 1. Train Discriminator
        # -----------------------------

        optimizer_d.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            generated = generator(grayscale)

            real_prediction = discriminator(
                grayscale,
                target,
            )

            fake_prediction = discriminator(
                grayscale,
                generated.detach(),
            )

            real_labels = torch.ones_like(real_prediction)
            fake_labels = torch.zeros_like(fake_prediction)

            real_loss = criterion_gan(
                real_prediction,
                real_labels,
            )

            fake_loss = criterion_gan(
                fake_prediction,
                fake_labels,
            )

            d_loss = (real_loss + fake_loss) * 0.5

        scaler.scale(d_loss).backward()
        scaler.step(optimizer_d)

        # -----------------------------
        # 2. Train Generator
        # -----------------------------

        optimizer_g.zero_grad(set_to_none=True)

        # Do not calculate discriminator parameter gradients
        # during the generator update.
        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            generated = generator(grayscale)

            fake_prediction = discriminator(
                grayscale,
                generated,
            )

            valid_labels = torch.ones_like(fake_prediction)

            adversarial_loss = criterion_gan(
                fake_prediction,
                valid_labels,
            )

            l1_loss = criterion_l1(
                generated,
                target,
            )

            g_loss = (
                adversarial_loss
                + config.LAMBDA_L1 * l1_loss
            )

        scaler.scale(g_loss).backward()
        scaler.step(optimizer_g)

        scaler.update()

        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()
        total_l1_loss += l1_loss.item()

        last_grayscale = grayscale.detach()
        last_generated = generated.detach()
        last_target = target.detach()

        progress.set_postfix(
            G=f"{g_loss.item():.4f}",
            D=f"{d_loss.item():.4f}",
            L1=f"{l1_loss.item():.4f}",
        )

    number_of_batches = max(len(train_loader), 1)

    return {
        "g_loss": total_g_loss / number_of_batches,
        "d_loss": total_d_loss / number_of_batches,
        "l1_loss": total_l1_loss / number_of_batches,
        "preview": (
            last_grayscale,
            last_generated,
            last_target,
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train the paired-image Pix2Pix colorization model."
    )
    parser.add_argument(
        "--top-loss-count",
        type=int,
        default=None,
        help="Fine-tune only the N highest-L1 training images from the loss CSV.",
    )
    parser.add_argument(
        "--top-loss-csv",
        type=Path,
        default=config.TRAIN_RESULTS_DIR / "per_image_l1.csv",
        help="Per-image loss CSV used with --top-loss-count.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Epoch limit for normal training, or additional epochs in top-loss mode.",
    )
    args = parser.parse_args()

    if args.top_loss_count is not None and args.top_loss_count < 1:
        parser.error("--top-loss-count must be at least 1")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")

    top_loss_mode = args.top_loss_count is not None
    if top_loss_mode and args.epochs is None:
        parser.error("--epochs is required with --top-loss-count")

    if top_loss_mode:
        run_name = f"top{args.top_loss_count}_finetune"
        output_dir = config.OUTPUT_DIR / run_name
        checkpoint_output_path = config.CHECKPOINT_DIR / f"{run_name}_last.pth"
        best_checkpoint_output_path = (
            config.CHECKPOINT_DIR / f"{run_name}_best.pth"
        )
        resume_path = (
            checkpoint_output_path
            if checkpoint_output_path.exists()
            else config.CHECKPOINT_PATH
        )
        metrics_path = output_dir / "training_metrics.csv"
        samples_dir = output_dir / "samples"
        test_results_dir = output_dir / "test_results"
    else:
        output_dir = config.OUTPUT_DIR
        checkpoint_output_path = config.CHECKPOINT_PATH
        best_checkpoint_output_path = config.BEST_CHECKPOINT_PATH
        resume_path = config.CHECKPOINT_PATH
        metrics_path = config.OUTPUT_DIR / "training_metrics.csv"
        samples_dir = config.SAMPLES_DIR
        test_results_dir = config.TEST_RESULTS_DIR

    set_seed(config.SEED)
    extra_directories = (
        [output_dir, samples_dir, test_results_dir]
        if top_loss_mode
        else []
    )
    make_directories(extra_directories)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = (
        config.USE_AMP
        and device.type == "cuda"
    )

    print(f"Device: {device}")
    print(f"Mixed precision: {use_amp}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # -----------------------------
    # Datasets
    # -----------------------------

    selected_rows = None
    selected_filenames = None
    if top_loss_mode:
        if not args.top_loss_csv.exists():
            raise FileNotFoundError(
                f"Top-loss CSV not found: {args.top_loss_csv}"
            )
        selected_rows, selected_filenames = load_top_loss_filenames(
            args.top_loss_csv,
            args.top_loss_count,
        )
        selection_path = output_dir / "selected_images.csv"
        with open(selection_path, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["rank", "filename", "l1_loss"],
            )
            writer.writeheader()
            for rank, row in enumerate(selected_rows, start=1):
                writer.writerow({
                    "rank": rank,
                    "filename": row["filename"],
                    "l1_loss": row["l1_loss"],
                })
        print(
            f"Selected {len(selected_filenames)} highest-loss images "
            f"from {args.top_loss_csv}."
        )

    full_train_dataset = ColorizationDataset(
        config.TRAIN_BLACK_DIR,
        config.TRAIN_COLOR_DIR,
        image_size=config.IMAGE_SIZE,
        augment=True,
        filenames=selected_filenames,
    )

    validation_dataset = ColorizationDataset(
        config.TRAIN_BLACK_DIR,
        config.TRAIN_COLOR_DIR,
        image_size=config.IMAGE_SIZE,
        augment=False,
        filenames=selected_filenames,
    )

    validation_size = max(
        1,
        int(len(full_train_dataset) * config.VALIDATION_FRACTION),
    )
    training_size = len(full_train_dataset) - validation_size
    training_indices, validation_indices = random_split(
        range(len(full_train_dataset)),
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(config.SEED),
    )
    train_dataset = torch.utils.data.Subset(
        full_train_dataset,
        list(training_indices.indices),
    )
    held_out_dataset = torch.utils.data.Subset(
        validation_dataset,
        list(validation_indices.indices),
    )
    print(
        f"Training pairs: {training_size}; validation pairs: {validation_size}."
    )

    # Test data is loaded separately.
    # It is never passed to the optimizer.
    test_dataset = ColorizationDataset(
        config.TEST_BLACK_DIR,
        config.TEST_COLOR_DIR,
        image_size=config.IMAGE_SIZE,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    validation_loader = DataLoader(
        held_out_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    if len(train_loader) == 0:
        raise RuntimeError(
            "Training DataLoader is empty. "
            "Check your dataset size and batch size."
        )

    # -----------------------------
    # Models
    # -----------------------------

    generator = UNetGenerator(
        base_channels=config.BASE_CHANNELS,
    ).to(device)

    discriminator = PatchGANDiscriminator(
        base_channels=config.BASE_CHANNELS,
    ).to(device)

    # -----------------------------
    # Optimizers and losses
    # -----------------------------

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.BETA1, config.BETA2),
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.BETA1, config.BETA2),
    )

    scheduler_g = torch.optim.lr_scheduler.StepLR(
        optimizer_g,
        step_size=config.LR_DECAY_STEP_EPOCHS,
        gamma=config.LR_DECAY_GAMMA,
    )
    scheduler_d = torch.optim.lr_scheduler.StepLR(
        optimizer_d,
        step_size=config.LR_DECAY_STEP_EPOCHS,
        gamma=config.LR_DECAY_GAMMA,
    )

    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    # -----------------------------
    # Resume checkpoint
    # -----------------------------

    start_epoch, checkpoint_best_validation_l1 = load_checkpoint(
        resume_path,
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        scaler,
        device,
        scheduler_g=scheduler_g,
        scheduler_d=scheduler_d,
        continuation_lr=config.CONTINUATION_LEARNING_RATE,
    )

    expected_header = [
        "epoch",
        "generator_loss",
        "discriminator_loss",
        "l1_loss",
        "validation_l1",
        "learning_rate",
    ]
    if metrics_path.exists():
        with open(metrics_path, newline="") as file:
            existing_header = next(csv.reader(file), [])
        if existing_header != expected_header:
            legacy_path = output_dir / "training_metrics_legacy.csv"
            metrics_path.replace(legacy_path)

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(expected_header)

    if top_loss_mode and best_checkpoint_output_path.exists():
        best_validation_l1 = checkpoint_best_validation_l1
    elif top_loss_mode:
        best_validation_l1 = float("inf")
    else:
        best_validation_l1 = checkpoint_best_validation_l1

    if top_loss_mode:
        final_epoch = start_epoch + args.epochs - 1
    else:
        final_epoch = (
            args.epochs
            if args.epochs is not None
            else config.EPOCHS
        )

    # -----------------------------
    # Training
    # -----------------------------

    for epoch in range(start_epoch, final_epoch + 1):
        results = train_one_epoch(
            generator,
            discriminator,
            train_loader,
            optimizer_g,
            optimizer_d,
            criterion_gan,
            criterion_l1,
            scaler,
            device,
            use_amp,
            epoch,
        )

        print(
            f"\nEpoch [{epoch}/{final_epoch}] "
            f"G: {results['g_loss']:.4f} "
            f"D: {results['d_loss']:.4f} "
            f"L1: {results['l1_loss']:.4f}"
        )

        validation_l1 = evaluate_l1(
            generator,
            validation_loader,
            criterion_l1,
            device,
        )
        learning_rate = optimizer_g.param_groups[0]["lr"]
        print(f"Held-out validation L1: {validation_l1:.6f}")

        if validation_l1 < best_validation_l1:
            best_validation_l1 = validation_l1
            save_checkpoint(
                best_checkpoint_output_path,
                epoch,
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                scaler,
                scheduler_g,
                scheduler_d,
                best_validation_l1,
            )
            print(
                f"Saved improved best checkpoint "
                f"(validation L1: {best_validation_l1:.6f})."
            )

        # Save comparison image every epoch.
        grayscale, generated, target = results["preview"]

        sample_path = (
            samples_dir
            / f"epoch_{epoch:04d}.png"
        )

        save_comparison(
            grayscale.cpu(),
            generated.cpu(),
            target.cpu(),
            sample_path,
        )

        # Append training metrics.
        with open(metrics_path, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    epoch,
                    results["g_loss"],
                    results["d_loss"],
                    results["l1_loss"],
                    validation_l1,
                    learning_rate,
                ]
            )

        # Overwrite the same checkpoint every epoch.
        # Only the latest checkpoint is retained.
        save_checkpoint(
            checkpoint_output_path,
            epoch,
            generator,
            discriminator,
            optimizer_g,
            optimizer_d,
            scaler,
            scheduler_g,
            scheduler_d,
            best_validation_l1 if best_validation_l1 != float("inf") else None,
        )

        scheduler_g.step()
        scheduler_d.step()

    # -----------------------------
    # Final testing
    # -----------------------------

    print("\nTraining completed. Starting final test...")

    test_l1 = generate_test_results(
        generator,
        test_loader,
        device,
        test_results_dir,
    )

    print(f"Final test L1 loss: {test_l1:.6f}")
    print("All testing results have been saved.")


if __name__ == "__main__":
    main()