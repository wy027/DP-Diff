from pathlib import Path
import random

import cv2
import numpy as np
import torch.utils.data as data
from torchvision.transforms import ToTensor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def random_crop(image: np.ndarray, crop_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height < crop_size or width < crop_size:
        scale = crop_size / min(height, width)
        height = round(height * scale)
        width = round(width * scale)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
    top = np.random.randint(0, height - crop_size + 1)
    left = np.random.randint(0, width - crop_size + 1)
    return image[top : top + crop_size, left : left + crop_size]


def add_jpeg_noise(image: np.ndarray) -> np.ndarray:
    quality = random.randint(30, 95)
    uint8_image = np.uint8((image.clip(0, 1) * 255).round())
    success, encoded = cv2.imencode(
        ".jpg",
        uint8_image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not success:
        raise RuntimeError("failed to encode JPEG augmentation")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR).astype(np.float32) / 255.0


class PairedDataset(data.Dataset):
    def __init__(
        self,
        input_folder: str,
        target_folder: str,
        crop_size: int = 512,
        prompt: str = "a clear daytime image",
    ):
        super().__init__()
        self.input_folder = Path(input_folder)
        self.target_folder = Path(target_folder)
        self.crop_size = int(crop_size)
        self.prompt = prompt
        self.image_names = sorted(
            path.name
            for path in self.input_folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_names:
            raise ValueError(f"no training images found in {self.input_folder}")

        self.target_paths = []
        for name in self.image_names:
            stem = Path(name).stem
            candidates = (
                self.target_folder / name,
                self.target_folder / f"{stem}.jpg",
                self.target_folder / f"{stem.split('_')[0]}.jpg",
                self.target_folder / f"{stem.rsplit('_', 1)[0]}.jpg",
            )
            target = next((path for path in candidates if path.is_file()), None)
            if target is None:
                raise FileNotFoundError(f"No matching target for {name} in {self.target_folder}")
            self.target_paths.append(target)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]
        input_image = cv2.imread(str(self.input_folder / image_name))
        target_image = cv2.imread(str(self.target_paths[index]))
        if input_image is None or target_image is None:
            raise RuntimeError(f"failed to read paired image: {image_name}")
        if input_image.shape[:2] != target_image.shape[:2]:
            raise ValueError(
                f"paired images must have the same size: {image_name}, "
                f"input={input_image.shape[:2]}, target={target_image.shape[:2]}"
            )

        pair = random_crop(
            np.concatenate([target_image, input_image], axis=2),
            self.crop_size,
        )
        target_image = pair[:, :, :3].astype(np.float32) / 255.0
        input_image = pair[:, :, 3:].astype(np.float32) / 255.0
        if np.random.rand() < 0.5:
            input_image = add_jpeg_noise(input_image)

        target_tensor = ToTensor()(cv2.cvtColor(target_image, cv2.COLOR_BGR2RGB))
        input_tensor = ToTensor()(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB))
        target_tensor = (target_tensor * 2.0 - 1.0).clamp(-1.0, 1.0)
        return target_tensor, input_tensor.clamp(0.0, 1.0), self.prompt
