# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Modified work Copyright (c) 2026 Bowen Zheng
# The Chinese University of Hong Kong, Shenzhen
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

import math
import os

import numpy as np
import PIL.Image
from torch.utils.data import Dataset

# Center and random crop adapted from ADM:
# https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126

def _resize_short_edge(pil_image, size):
    while min(pil_image.size) >= 2 * size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=PIL.Image.BOX
        )

    scale = size / min(pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=PIL.Image.BICUBIC
    )
    return np.asarray(pil_image)


def center_crop_arr(pil_image, image_size):
    arr = _resize_short_edge(pil_image, image_size)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


def random_crop_arr(pil_image, image_size, min_crop_frac=0.8, max_crop_frac=1.0):
    min_smaller_dim_size = math.ceil(image_size / max_crop_frac)
    max_smaller_dim_size = math.ceil(image_size / min_crop_frac)
    smaller_dim_size = np.random.randint(min_smaller_dim_size, max_smaller_dim_size + 1)

    arr = _resize_short_edge(pil_image, smaller_dim_size)
    crop_y = np.random.randint(0, arr.shape[0] - image_size + 1)
    crop_x = np.random.randint(0, arr.shape[1] - image_size + 1)
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


class ImageFolderDataset(Dataset):
    """Read one labeled split from <split>/<class>/<image>."""

    def __init__(self, path, resolution, *, num_classes=1001, training=False, max_size=None):
        self.root = os.fspath(path)
        self._resolution = resolution
        self.training = training
        PIL.Image.init()
        classes = []
        with os.scandir(self.root) as entries:
            for entry in entries:
                if entry.is_dir():
                    classes.append(entry.name)
                elif os.path.splitext(entry.name)[1].lower() in PIL.Image.EXTENSION:
                    raise ValueError(f"Image must be inside a class directory: {entry.path}")
        self.classes = tuple(sorted(classes))
        if not self.classes or len(self.classes) != num_classes - 1:
            raise ValueError(
                f"Expected {num_classes - 1} class directories in {path}, found {len(self.classes)}. "
                "Use the complete split and --max-images to reconstruct a subset."
            )
        self._class_ids = {name: index for index, name in enumerate(self.classes)}
        self._files = []
        for name in self.classes:
            start = len(self._files)
            for directory, _, files in os.walk(os.path.join(self.root, name)):
                relative = os.path.relpath(directory, self.root)
                self._files.extend(
                    os.path.join(relative, filename) for filename in files
                    if os.path.splitext(filename)[1].lower() in PIL.Image.EXTENSION
                )
            if len(self._files) == start:
                raise ValueError(f"Class directory contains no images: {os.path.join(self.root, name)}")
        self._files.sort()

        if max_size is not None and max_size < len(self._files):
            chosen = np.random.RandomState(0).permutation(len(self._files))[:max_size]
            self._files = [self._files[index] for index in np.sort(chosen)]

    def __len__(self):
        return len(self._files)

    def relative_path(self, index):
        return self._files[index]

    def __getitem__(self, index):
        relative = self._files[index]
        with PIL.Image.open(os.path.join(self.root, relative)) as source:
            rgb = source.convert("RGB")
        crop = random_crop_arr if self.training else center_crop_arr
        image = crop(rgb, self._resolution).transpose(2, 0, 1)
        if self.training and np.random.random() < 0.5:
            image = image[:, :, ::-1]
        class_name = relative.split(os.sep, 1)[0]
        return image.copy(), self._class_ids[class_name]
