from pathlib import Path
from dotenv import dotenv_values
import torch
import torchvision.transforms as transforms
from torchvision.transforms import v2 as tv2
from torchvision.transforms import InterpolationMode
import timm
from timm.data import resolve_data_config, resolve_model_data_config
from timm.data.transforms_factory import create_transform
from torchvision import models
import kornia
import kornia.augmentation as K
from kornia.constants import Resample, SamplePadding
from kornia.color import rgb_to_grayscale, rgb_to_lab
from kornia.filters import median_blur
from kornia.augmentation._2d.intensity.base import IntensityAugmentationBase2D
from kornia.enhance import normalize_min_max
import random
from functools import partial


class NormalizeMinMax(IntensityAugmentationBase2D):
    def __init__(
        self,
        min_val=0.0,
        max_val=1.0,
        eps=1e-06,
        p=1.0,
        keepdim=False,
    ):
        super().__init__(p=p, same_on_batch=True, keepdim=keepdim)
        self.flags = {"min_val": min_val, "max_val": max_val, "eps": eps}

    def apply_transform(self, input, params, flags, transform=None):
        return normalize_min_max(
            input, flags["min_val"], flags["max_val"], flags["eps"]
        )


class DataTransforms:
    def __init__(self, transform_input_size=(3, 256, 256), norm_params=None):
        self.transform_input_size = transform_input_size

        self.resize_crop_size = self._get_resize_crop_size()
        ##################################################################
        self.resize = self.init_resize(self.resize_crop_size["resize_size"])

        self.preproc = self.init_default_preproc(norm_params)

        self.img_only_aug = self.init_img_only_aug()
        self.shape_aug = self.init_shape_aug()
        ##################################################################
        self.np_uint8_to_torch_uint8 = tv2.Compose(
            [
                tv2.ToImage(),
                tv2.ToDtype(torch.uint8, scale=True),
            ]
        )
        self.np_uint8_to_torch_float = tv2.Compose(
            [
                tv2.ToImage(),
                tv2.ToDtype(torch.float32, scale=True),
            ]
        )
        self.torch_float_to_torch_uint8 = tv2.ToDtype(torch.uint8, scale=True)
        self.torch_uint8_to_torch_float = tv2.ToDtype(torch.float32, scale=True)
        self.torch_uint8_to_torch_float_no_scale = tv2.ToDtype(
            torch.float32, scale=False
        )

        ##################################################################

    def _get_resize_crop_size(self):
        # C x H x W
        # or H x W x C
        # or H x W
        resize_size = self.transform_input_size[1:]
        crop_size = self.transform_input_size[1:]
        return {"resize_size": resize_size, "crop_size": crop_size}

    def init_resize(self, resize_size_hw):
        return {
            "image": K.Resize(
                size=resize_size_hw,
                antialias=True,
                resample=2,
            ),
            "map": K.Resize(
                size=resize_size_hw,
                antialias=False,
                resample=0,
            ),
        }

    def init_default_preproc(self, norm_params):
        if norm_params["method"] == "imagenet":
            norm = K.Normalize(
                mean=torch.tensor([0.485, 0.456, 0.406]),
                std=torch.tensor([0.229, 0.224, 0.225]),
            )
        elif norm_params["method"] == "meanstd":
            norm = K.Normalize(
                mean=norm_params.get("mean", torch.tensor([0.5, 0.5, 0.5])),
                std=norm_params.get("std", torch.tensor([0.5, 0.5, 0.5])),
            )
        elif norm_params["method"] == "minmax":
            norm = NormalizeMinMax(
                # for non-pretrained models defaults
                min_val=norm_params.get("min_val", 0.0),
                max_val=norm_params.get("max_val", 1.0),
                eps=norm_params.get("eps", 1e-06),
            )
        elif norm_params is None or len(norm_params.keys()) == 0:
            norm = K.Identity()
            print("[Warn] Skipping data normalization")
        else:
            raise ValueError("Invalid Normalization Method")

        return K.AugmentationSequential(
            K.Resize(
                size=self.resize_crop_size["resize_size"],
                antialias=True,
                resample=2,
            ),
            K.CenterCrop(
                size=self.resize_crop_size["crop_size"],
            ),
            norm,
            same_on_batch=True,
        )

    def init_img_only_aug(self):
        return K.AugmentationSequential(
            ### Color Augmentation
            K.AugmentationSequential(
                random.choice(
                    [
                        K.ColorJiggle(
                            brightness=0.1,
                            contrast=0.1,
                            saturation=0.1,
                            hue=0.01,
                        ),
                        K.ColorJitter(
                            brightness=0.1,
                            contrast=0.1,
                            saturation=0.1,
                            hue=0.01,
                        ),
                        K.RandomHue(
                            hue=(-0.01, 0.01),
                        ),
                    ]
                ),
                random_apply=1,
                random_apply_weights=[0.7],
                same_on_batch=False,
            ),
            ### Grayscale Augmentation
            K.RandomGrayscale(p=0.1),
            ### Blur Augmentation
            K.AugmentationSequential(
                random.choice(
                    [
                        K.RandomGaussianBlur(
                            kernel_size=(3, 3), sigma=(0.1, 2.0), p=0.2
                        ),
                        K.RandomMedianBlur(kernel_size=(3, 3), p=0.2),
                        K.RandomMotionBlur(
                            kernel_size=(3, 3),
                            angle=(0, 360),
                            direction=0.0,
                            # resample=2,
                            p=0.2,
                        ),
                    ]
                ),
                random_apply=1,
                random_apply_weights=[0.2],
                same_on_batch=False,
            ),
            ###
            same_on_batch=False,
            data_keys=["input"],
        )

    def init_shape_aug(self):
        return K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            K.RandomVerticalFlip(p=0.5),
            # K.RandomRotation(degrees=360, p=0.5, align_corners=True),
            data_keys=["input", "mask"],
        )

    def np_to_torch(self, images, masks, gradient_maps):
        return (
            torch.stack([self.np_uint8_to_torch_float(image) for image in images]),
            torch.from_numpy(masks).to(torch.uint8),
            torch.from_numpy(gradient_maps).to(torch.float32),
        )

    def _augment_color_shape_batch(self, images, masks, gradient_maps):
        augmented_images, augmented_merged_masks_hv = self.shape_aug(
            self.img_only_aug(images), torch.cat([masks, gradient_maps], dim=1)
        )
        return (
            augmented_images,  # augmented_images
            augmented_merged_masks_hv[:, : masks.size(1)],  # augmented_masks
            augmented_merged_masks_hv[:, masks.size(1) :],  # augmented_gradient_maps
        )


if __name__ == "__main__":
    transforms = DataTransforms()

    aug_images, aug_masks, aug_gradient_maps = transforms._augment_color_shape_batch(
        *transforms.np_to_torch(
            torch.rand(8, 224, 224, 3).mul(255).to(torch.uint8).numpy(),
            torch.rand(8, 8, 224, 224).mul(255).to(torch.uint8).numpy(),
            torch.rand(8, 2, 224, 224).to(torch.float32).numpy(),
        )
    )
    print("Augmented Images Shape:", aug_images.shape)
    print("Augmented Masks Shape:", aug_masks.shape)
    print("Augmented Gradient Maps Shape:", aug_gradient_maps.shape)
    print()
    print(f"Preprocessing function: \n{transforms.preproc}")
