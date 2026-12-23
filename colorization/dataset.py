from pathlib import Path
from PIL import Image
import random

import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.transforms import RandomResizedCrop


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


class ColorizationDataset(Dataset):
    def __init__(
        self,
        black_dir: str | Path,
        color_dir: str | Path,
        image_size: int = 256,
        augment: bool = False,
        filenames: set[str] | None = None,
    ):
        self.black_dir = Path(black_dir)
        self.color_dir = Path(color_dir)

        self.image_size = image_size
        self.augment = augment

        if not self.black_dir.exists():
            raise FileNotFoundError(self.black_dir)

        if not self.color_dir.exists():
            raise FileNotFoundError(self.color_dir)

        black_files = {
            p.relative_to(self.black_dir)
            for p in self.black_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }

        color_files = {
            p.relative_to(self.color_dir)
            for p in self.color_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }

        common_files = sorted(black_files & color_files)

        if filenames is not None:
            available_names = {relative_path.name for relative_path in common_files}
            missing_names = filenames - available_names
            if missing_names:
                missing_preview = ", ".join(sorted(missing_names)[:5])
                raise RuntimeError(
                    f"{len(missing_names)} selected image pairs are missing "
                    f"from the dataset (for example: {missing_preview})."
                )
            common_files = [
                relative_path
                for relative_path in common_files
                if relative_path.name in filenames
            ]

        if not common_files:
            raise RuntimeError(
                "No matching image pairs found. "
                "Check that grayscale and color images have "
                "the same relative paths and filenames."
            )

        missing_color = len(black_files - color_files)
        missing_black = len(color_files - black_files)

        if missing_color or missing_black:
            print(
                f"Warning: {missing_color} grayscale images "
                f"and {missing_black} color images have no pair."
            )

        self.image_pairs = [
            (
                self.black_dir / relative_path,
                self.color_dir / relative_path,
            )
            for relative_path in common_files
        ]

        print(f"Loaded {len(self.image_pairs)} image pairs.")

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, index):
        black_path, color_path = self.image_pairs[index]

        grayscale = Image.open(black_path).convert("L")
        color = Image.open(color_path).convert("RGB")

        # Preserve aspect ratio by resizing the shorter side to image_size,
        # then crop to the square model input.
        grayscale = TF.resize(
            grayscale,
            self.image_size,
            interpolation=InterpolationMode.BICUBIC,
        )

        color = TF.resize(
            color,
            self.image_size,
            interpolation=InterpolationMode.BICUBIC,
        )

        if self.augment:
            i, j, h, w = RandomResizedCrop.get_params(
                grayscale,
                scale=(0.9, 1.0),
                ratio=(0.75, 1.3333333333333333),
            )
            grayscale = TF.resized_crop(
                grayscale,
                i,
                j,
                h,
                w,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BICUBIC,
            )
            color = TF.resized_crop(
                color,
                i,
                j,
                h,
                w,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BICUBIC,
            )

            if random.random() > 0.5:
                grayscale = TF.hflip(grayscale)
                color = TF.hflip(color)
        else:
            grayscale = TF.center_crop(grayscale, [self.image_size, self.image_size])
            color = TF.center_crop(color, [self.image_size, self.image_size])

        grayscale = TF.to_tensor(grayscale)
        color = TF.to_tensor(color)

        # Convert [0, 1] to [-1, 1].
        grayscale = TF.normalize(
            grayscale,
            mean=[0.5],
            std=[0.5],
        )

        color = TF.normalize(
            color,
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        )

        return {
            "grayscale": grayscale,
            "color": color,
            "filename": str(black_path.name),
        }