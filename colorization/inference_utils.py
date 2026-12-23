import csv
from pathlib import Path

import torch

from colorization.utils import save_comparison


@torch.no_grad()
def generate_test_results(
    generator,
    test_loader,
    device,
    output_dir,
):
    generator.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_l1 = 0.0
    total_images = 0
    image_results = []

    for batch in test_loader:
        grayscale = batch["grayscale"].to(device)
        target = batch["color"].to(device)
        filenames = batch["filename"]

        generated = generator(grayscale)

        batch_l1 = torch.nn.functional.l1_loss(
            generated,
            target,
            reduction="none",
        ).mean(dim=(1, 2, 3))

        for index, filename in enumerate(filenames):
            safe_name = Path(filename).stem + ".png"

            save_comparison(
                grayscale[index:index + 1].cpu(),
                generated[index:index + 1].cpu(),
                target[index:index + 1].cpu(),
                output_dir / safe_name,
            )

            image_l1 = batch_l1[index].item()
            image_results.append((filename, image_l1, safe_name))
            total_l1 += image_l1
            total_images += 1

    average_l1 = total_l1 / max(total_images, 1)

    metrics_path = output_dir / "per_image_l1.csv"
    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "l1_loss", "comparison_image"])
        writer.writerows(
            sorted(image_results, key=lambda result: result[1], reverse=True)
        )

    print(f"Images evaluated: {total_images}")
    print(f"Average L1 loss: {average_l1:.6f}")
    print(f"Per-image losses (worst first): {metrics_path}")

    return average_l1