from pathlib import Path

import torch
from torchvision.utils import save_image


def denormalize(tensor):
    return (tensor.clamp(-1, 1) + 1.0) / 2.0


def save_comparison(
    grayscale,
    generated,
    target,
    path,
):
    """
    Save a horizontal comparison:
    grayscale | generated color | target color
    """

    grayscale_rgb = grayscale.repeat(1, 3, 1, 1)

    comparison = torch.cat(
        [
            denormalize(grayscale_rgb),
            denormalize(generated),
            denormalize(target),
        ],
        dim=3,
    )

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_image(comparison, path)


def save_checkpoint(
    path,
    epoch,
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    scaler,
    scheduler_g=None,
    scheduler_d=None,
    best_validation_l1=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "scaler": scaler.state_dict(),
    }

    temporary_path = path.with_suffix(".tmp")

    if scheduler_g is not None:
        checkpoint["scheduler_g"] = scheduler_g.state_dict()
    if scheduler_d is not None:
        checkpoint["scheduler_d"] = scheduler_d.state_dict()
    if best_validation_l1 is not None:
        checkpoint["best_validation_l1"] = best_validation_l1

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(
    path,
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    scaler,
    device,
    scheduler_g=None,
    scheduler_d=None,
    continuation_lr=None,
):
    path = Path(path)

    if not path.exists():
        print("No checkpoint found. Starting from epoch 1.")
        return 1, float("inf")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])

    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d"])

    scaler.load_state_dict(checkpoint["scaler"])

    schedulers_loaded = False
    if scheduler_g is not None and "scheduler_g" in checkpoint:
        scheduler_g.load_state_dict(checkpoint["scheduler_g"])
        schedulers_loaded = True
    if scheduler_d is not None and "scheduler_d" in checkpoint:
        scheduler_d.load_state_dict(checkpoint["scheduler_d"])

    if not schedulers_loaded and continuation_lr is not None:
        for optimizer in (optimizer_g, optimizer_d):
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = continuation_lr

        for scheduler in (scheduler_g, scheduler_d):
            if scheduler is not None:
                scheduler.base_lrs = [continuation_lr] * len(scheduler.base_lrs)
                for parameter_group, initial_lr in zip(
                    scheduler.optimizer.param_groups,
                    scheduler.base_lrs,
                ):
                    parameter_group["initial_lr"] = initial_lr

    next_epoch = checkpoint["epoch"] + 1

    print(f"Resuming training from epoch {next_epoch}.")

    return next_epoch, checkpoint.get("best_validation_l1", float("inf"))