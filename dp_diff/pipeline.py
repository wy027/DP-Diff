import torch
from torch.nn import functional as F


def pad_to_multiples_of(images: torch.Tensor, multiple: int) -> torch.Tensor:
    _, _, height, width = images.shape
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if pad_height == 0 and pad_width == 0:
        return images.clone()
    return F.pad(images, (0, pad_width, 0, pad_height), value=0)
