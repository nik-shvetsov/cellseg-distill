import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import polars as pl
import lightning as L
from augs import DataTransforms
from torchvision.transforms.v2.functional import to_dtype
from utils import normalize_field, extend_centers
import scipy.ndimage as ndi
from sklearn.model_selection import train_test_split


class CellDataset(Dataset):
    def __init__(
        self,
        data_dir,
        labels,  # {0: 'background', 1: 'neoplastic', 2: 'lymphocyte', 3: 'connective', 4: 'dead', 5: 'epithelial', 6: 'macrophage', 7: 'neutrophil'}
        grad_map_type,  # ['hovernet', 'cellpose', None]
        selected_folds,
        kfold=3,
        clip_to_min_cls_count=False,
        kfold_seed=42,
        clip_seed=42,
    ):
        self.data_dir = Path(data_dir)
        self.kfold = kfold
        self.clip_to_min_cls_count = clip_to_min_cls_count
        self.kfold_seed = kfold_seed
        self.clip_seed = clip_seed

        self.labels = labels
        self.n_classes = len(self.labels)
        self.type_classes = {v: k for k, v in self.labels.items()}

        self.grad_map_type = grad_map_type
        assert self.grad_map_type in [
            "hovernet",
            "cellpose",
            None,
        ], "grad_map_type must be one of ['hovernet', 'cellpose', None]"

        # imgs_dir = Path(self.data_dir, "images")
        # masks_dir = Path(self.data_dir, "masks")
        # assert imgs_dir.is_dir(), f"Error: 'images' directory not found: {imgs_dir}"
        # assert masks_dir.is_dir(), f"Error: 'masks' directory not found: {masks_dir}"

        # img_paths = [x for x in Path(imgs_dir).rglob("*.png")]
        # assert len(img_paths) > 0, "No images found in the data_dir"
        # mask_paths = [Path(masks_dir, f"{x.stem}.npy") for x in img_paths]

        img_paths = [x for x in Path(self.data_dir).rglob("*.png")]

        mask_paths = [x for x in Path(self.data_dir).rglob("*.npy")]
        mask_dict = {x.stem: x for x in mask_paths}
        mask_paths = [mask_dict[x.stem] for x in img_paths]

        assert len(img_paths) > 0, "No images found in the data_dir"
        assert len(mask_paths) > 0, "No masks found in the data_dir"
        assert [Path(x).stem for x in img_paths] == [
            Path(x).stem for x in mask_paths
        ], "Mismatch between image and mask files"

        dataframe = pl.DataFrame(
            {
                "index": range(len(img_paths)),
                "img_path": [str(x) for x in img_paths],
                "mask_path": [str(x) for x in mask_paths],
            }
        )

        if clip_to_min_cls_count:
            assert kfold == 1, "clip_to_min_cls_count can only be used with kfold = 1"
            # find minimum counts of label column
            min_size = list(dataframe["label"].value_counts().min()["count"])[0]
            dataframe = dataframe.group_by("label").map_groups(
                lambda group: group.sample(n=min_size, seed=clip_seed)
            )

        # Split the data into different k-folds
        assert kfold >= 1, "kfold must be equal or greater than 1"
        dataframe_all_fold = self.split_fold(dataframe, kfold, seed=kfold_seed)

        if isinstance(selected_folds, int):
            selected_folds = [selected_folds]
        assert all(
            [0 < x <= kfold for x in selected_folds]
        ), "Selected_fold must be in range [1, kfold]"

        self.dataframe = dataframe_all_fold.filter(pl.col("fold").is_in(selected_folds))
        self.img_paths = [x for x in self.dataframe["img_path"]]
        self.mask_paths = [x for x in self.dataframe["mask_path"]]

        ###

    def get_cell_label_weights(
        self,
        multipliers,
        raw=False,
    ):
        channels = [x for x in self.labels.values() if x != "background"]
        cell_counts = {cell_name: 0 for cell_name in channels}
        for row in self.dataframe.to_dicts():
            mask = np.load(row["mask_path"])
            for channel, cell_name in enumerate(channels):
                _, num_features = ndi.label(mask[channel, :, :])
                cell_counts[cell_name] += num_features
        total_samples = sum(cell_counts.values())

        base_class_weights = {
            cell_type: total_samples / count for cell_type, count in cell_counts.items()
        }
        adjusted_weights = {
            cls: base_class_weights[cls] * multipliers[cls] for cls in cell_counts
        }
        raw_weights = torch.tensor(list(adjusted_weights.values()), dtype=torch.float32)
        if raw:
            return torch.cat([torch.tensor([0.0]), raw_weights])
        else:
            adj_weights = raw_weights / raw_weights.sum()
            return torch.cat([torch.tensor([0.0]), adj_weights])

    def get_subset(self, splits):
        return CellDataset(
            data_dir=self.data_dir,
            labels=self.labels,
            grad_map_type=self.grad_map_type,
            selected_folds=splits,
            kfold=self.kfold,
            clip_to_min_cls_count=self.clip_to_min_cls_count,
            kfold_seed=self.kfold_seed,
            clip_seed=self.clip_seed,
        )

    def split_fold(self, dataframe, kfold, seed=42):
        def assign_folds(df):
            shuffled_df = df.sample(fraction=1.0, seed=seed)
            fold_numbers = (pl.arange(0, shuffled_df.height) % kfold) + 1
            return shuffled_df.with_columns(fold_numbers.alias("fold"))

        out_dataframe = assign_folds(dataframe)
        return out_dataframe.sort("index")

    @staticmethod
    def fix_duplicates(inst_map: np.ndarray) -> np.ndarray:
        """Re-label duplicated instances in an instance labelled mask.

        Parameters
        ----------
            inst_map : np.ndarray
                Instance labelled mask. Shape (H, W).

        Returns
        -------
            np.ndarray:
                The instance labelled mask without duplicated indices.
                Shape (H, W).
        """
        current_max_id = np.amax(inst_map)
        inst_list = list(np.unique(inst_map))
        if 0 in inst_list:
            inst_list.remove(0)

        for inst_id in inst_list:
            inst = np.array(inst_map == inst_id, np.uint8)
            remapped_ids = ndi.label(inst)[0]
            remapped_ids[remapped_ids > 1] += current_max_id
            inst_map[remapped_ids > 1] = remapped_ids[remapped_ids > 1]
            current_max_id = np.amax(inst_map)

        return inst_map

    ### cellpose
    @staticmethod
    def gen_flow_maps(inst_map: np.ndarray, pad: int = 1) -> np.ndarray:
        """Generate flow maps from inst maps like in CellPose.
        https://www.nature.com/articles/s41592-020-01018-x
        """

        ###############################################################
        H, W = inst_map.shape
        mu = np.zeros((2, H, W), np.float64)
        mu_c = np.zeros((H, W), np.float64)

        inst_list = list(np.unique(inst_map))
        if 0 in inst_list:
            inst_list.remove(0)

        # loop the instances
        for inst_id in inst_list:
            inst = np.array(inst_map == inst_id, np.int32)

            # padded bounding box of the instance
            sy, sx = ndi.find_objects(inst)[0]
            inst = np.pad(inst[sy, sx], pad)
            h, w = inst.shape

            # non-zero pixel indices in the bounding box
            y, x = np.nonzero(inst)

            # number of iterations for heat diffusion equation
            niter = 2 * np.int32((np.ptp(x) + np.ptp(y)))

            # center of mass for the instance
            ymed = np.median(y)
            xmed = np.median(x)
            imin = np.argmin((x - xmed) ** 2 + (y - ymed) ** 2)
            xmed = np.array([x[imin]], np.int32)
            ymed = np.array([y[imin]], np.int32)

            # solve heat equation
            T = np.zeros(h * w, dtype=np.float64)
            T = extend_centers(T, y, x, ymed, xmed, np.int32(w), np.int32(niter))
            T[(y + 1) * w + x + 1] = np.log(1.0 + T[(y + 1) * w + x + 1])

            # central difference approximation to first derivative
            dy = (T[(y + 1) * w + x] - T[(y - 1) * w + x]) / 2
            dx = (T[y * w + x + 1] - T[y * w + x - 1]) / 2

            mu[:, (sy.start + y - pad), (sx.start + x - pad)] = np.stack([dy, dx])
            mu_c[sy.start + y - pad, sx.start + x - pad] = T[y * w + x]  # heat diff

        mu = normalize_field(mu)

        return mu

    ### END cellpose

    ### hovernet
    @staticmethod
    def compute_hv_map(mask):
        assert (
            mask.ndim == 2
        ), f"Input mask has shape {mask.shape}. Expecting a mask with 2 dimensions (H, W)"

        out = np.zeros((2, mask.shape[0], mask.shape[1]))
        # each individual nucleus is indexed with a different number
        inst_list = list(np.unique(mask))

        try:
            inst_list.remove(0)  # 0 is background
        # TODO: change to specific exception
        except Exception:
            print(
                "No pixels with 0 label. This means that there are no background pixels. This may indicate a problem. Ignore this warning if this is expected/intended."
            )

        for inst_id in inst_list:
            # get the mask for the nucleus
            inst_map = mask == inst_id
            inst_map = inst_map.astype(np.uint8)
            contours, _ = cv2.findContours(
                inst_map, mode=cv2.RETR_LIST, method=cv2.CHAIN_APPROX_NONE
            )

            # get center of mass coords
            mom = cv2.moments(contours[0])
            com_x = mom["m10"] / (mom["m00"] + 1e-6)
            com_y = mom["m01"] / (mom["m00"] + 1e-6)
            inst_com = (int(com_y), int(com_x))

            inst_x_range = np.arange(1, inst_map.shape[1] + 1)
            inst_y_range = np.arange(1, inst_map.shape[0] + 1)
            # shifting center of pixels grid to instance center of mass
            inst_x_range -= inst_com[1]
            inst_y_range -= inst_com[0]

            inst_x, inst_y = np.meshgrid(inst_x_range, inst_y_range)

            # remove coord outside of instance
            inst_x[inst_map == 0] = 0
            inst_y[inst_map == 0] = 0
            inst_x = inst_x.astype("float32")
            inst_y = inst_y.astype("float32")

            # normalize min into -1 scale
            if np.min(inst_x) < 0:
                inst_x[inst_x < 0] /= -np.amin(inst_x[inst_x < 0])
            if np.min(inst_y) < 0:
                inst_y[inst_y < 0] /= -np.amin(inst_y[inst_y < 0])
            # normalize max into +1 scale
            if np.max(inst_x) > 0:
                inst_x[inst_x > 0] /= np.amax(inst_x[inst_x > 0])
            if np.max(inst_y) > 0:
                inst_y[inst_y > 0] /= np.amax(inst_y[inst_y > 0])

            # add to output mask
            # this works assuming background is 0, and each pixel is assigned to only one nucleus.
            out[0, :, :] += inst_x
            out[1, :, :] += inst_y
        return out

    ### END hovernet

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        fname = Path(self.img_paths[idx]).stem
        fid = f"{Path(self.img_paths[idx]).parent.parent.stem}_{fname}"
        img_path = Path(self.img_paths[idx])
        mask_path = Path(self.mask_paths[idx])

        img_np = cv2.cvtColor(
            cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )
        instances_mask = np.load(str(mask_path)).astype(np.uint16)

        mask_1c = self.fix_duplicates(np.sum(instances_mask, axis=0))

        if self.grad_map_type == "hovernet":
            grad_map = self.compute_hv_map(mask_1c)
        elif self.grad_map_type == "cellpose":
            grad_map = self.gen_flow_maps(mask_1c)
        else:
            grad_map = None

        mask_np = np.where(instances_mask > 0, 1, 0).astype(np.uint8)
        binary_instances_mask = (
            np.where(np.sum(mask_np, axis=0) > 0, 1, 0)[np.newaxis, :, :]
        ).squeeze()

        combined_class_mask = np.argmax(
            np.concatenate(
                [np.zeros_like(mask_np[0])[np.newaxis, :, :], mask_np], axis=0
            ),
            axis=0,
        )

        # if self.add_bg_mask:
        #     # append background mask to end of mask
        #     background_mask = np.where(np.sum(mask_np, axis=0) == 0, 1, 0)
        #     mask_np = np.concatenate(
        #         [background_mask[np.newaxis, :, :], mask_np], axis=0
        #     ).astype(np.uint8)

        out = {
            "image": img_np.astype(np.uint8),
            "type": combined_class_mask.astype(np.uint8),
            "inst": binary_instances_mask.astype(np.uint8),
            "file": fname,
        }
        if grad_map is not None:
            out[self.grad_map_type] = grad_map.astype(np.float32)

        # if return_inst_id_map:
        #     out["inst_id_map"] = mask_1c.astype(np.uint16)

        return out


class Augmentor(nn.Module):
    def __init__(
        self,
        transforms_cls_inst,
        grad_map_type,  # ['hovernet', 'cellpose', None]
        init_resize=False,
        img_only_aug=False,
        shape_aug=False,
        preproc=True,
        clamp_img_values=None,
        train_mode=True,
        proc_device="cuda",
        target_device="cuda",
    ):
        super().__init__()
        self.transforms = transforms_cls_inst
        self.grad_map_type = grad_map_type

        self.init_resize = init_resize
        self.img_only_aug = img_only_aug
        self.shape_aug = shape_aug

        self.preproc = preproc
        self.clamp = clamp_img_values
        self.train_mode = train_mode

        self.proc_device = proc_device
        self.target_device = target_device

    @torch.no_grad()
    def forward(self, x):
        # x is from Dataloader
        # x["image"]: torch.uint8 [B x H x W x C]    images
        # x["type"]: torch.uint8 [B x H x W]    type_maps
        # x["inst"]: torch.uint8 [B x H x W]  binary_maps
        # x[self.grad_map_type]: torch.float32 [B x 2 x H x W]  hv_maps

        # x = [x["image"], x["type"], x["inst"], x[self.grad_map_type]]

        x["image"] = self.transforms.torch_uint8_to_torch_float(
            x["image"].permute(0, 3, 1, 2)
        )
        x["type"] = self.transforms.torch_uint8_to_torch_float_no_scale(
            x["type"]
        ).unsqueeze(1)
        x["inst"] = self.transforms.torch_uint8_to_torch_float_no_scale(
            x["inst"]
        ).unsqueeze(1)
        # x[self.grad_map_type]

        for x_i in x.values():
            if isinstance(x_i, torch.Tensor):
                if x_i.device != self.proc_device:
                    x_i = x_i.to(self.proc_device)

        if self.img_only_aug:
            x["image"] = self.transforms.img_only_aug(x["image"])

        if self.shape_aug:
            if self.grad_map_type is not None:
                x["image"], masks_hv = self.transforms.shape_aug(
                    x["image"],
                    torch.cat(
                        [
                            torch.cat([x["type"], x["inst"]], dim=1),
                            x[self.grad_map_type],
                        ],
                        dim=1,
                    ),
                )
                x["type"] = masks_hv[:, 0, :, :].unsqueeze(1)
                x["inst"] = masks_hv[:, 1, :, :].unsqueeze(1)
                x[self.grad_map_type] = masks_hv[:, 2:, :, :]
            else:
                x["image"], masks = self.transforms.shape_aug(
                    x["image"], torch.cat([x["type"], x["inst"]], dim=1)
                )
                x["type"] = masks[:, 0, :, :].unsqueeze(1)
                x["inst"] = masks[:, 1, :, :].unsqueeze(1)

        # NB: ONLY image preprocessing is done here
        ### TODO: separate image preprocessing for teacher and student
        if self.preproc:
            x["image"] = self.transforms.preproc(x["image"])
        else:
            x["image"] = to_dtype(x["image"], torch.float32, scale=True)

        if self.clamp is not None:
            x["image"] = torch.clamp(x["image"], self.clamp[0], self.clamp[1])

        # NB: resize of all tensors
        if self.init_resize:
            x["image"] = self.transforms.resize["image"](x["image"])
            x["type"] = self.transforms.resize["map"](x["type"])
            x["inst"] = self.transforms.resize["map"](x["inst"])
            x[self.grad_map_type] = self.transforms.resize["map"](x[self.grad_map_type])

        # type checks
        # x["image"] = x["image"].float()
        x["type"] = x["type"].long().squeeze(1)
        x["inst"] = x["inst"].long().squeeze(1)
        # x[self.grad_map_type] = x[self.grad_map_type].float()

        for x_i in x.values():
            if isinstance(x_i, torch.Tensor):
                if x_i.device != self.target_device:
                    x_i = x_i.to(self.target_device)

        return x


class AugmentedDataLoader:
    def __init__(self, dataloader, augmentor):
        self.dataloader = dataloader
        self.augmentor = augmentor
        self.dataset = dataloader.dataset

    def __iter__(self):
        for batch_idx, x in enumerate(self.dataloader):
            yield self.augmentor(x)

    def __len__(self):
        return len(self.dataloader)


class CellDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        labels,
        kfold,
        grad_map_type,
        splits,  # {"train": [], "val": [], "test": []},
        resize_to=None,
        norm_params=None,
        clamp_img_values=None,
        clip_to_min_cls_count=False,
        kfold_seed=42,
        clip_seed=42,
        n_workers=1,
        train_batch_size=32,
        val_batch_size=32,
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.labels = labels
        # self.class_to_idx_dict = class_to_idx_dict
        self.kfold = kfold
        self.grad_map_type = grad_map_type

        assert splits.keys() == {
            "train",
            "val",
            "test",
        }, "splits must have keys ['train', 'val', 'test']"
        # assert that splits.values in lists are in range [1, kfold]
        assert all(
            [all([0 < x <= kfold for x in v]) for v in splits.values()]
        ), "Values in splits must be in range [1, kfold]"
        self.splits = splits

        self.clip_to_min_cls_count = clip_to_min_cls_count

        self.kfold_seed = kfold_seed
        self.clip_seed = clip_seed
        self.n_workers = n_workers
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.accelerator = accelerator

        if resize_to is not None:
            assert len(resize_to) == 2 and isinstance(
                resize_to, tuple
            ), "resize_to must be a tuple of 2 integers (H, W)"
            self.init_resize = True
            self.transforms = DataTransforms(
                transform_input_size=(3, *resize_to), norm_params=norm_params
            )
        else:
            self.init_resize = False
            self.transforms = DataTransforms(norm_params=norm_params)

        self.dataset = CellDataset(
            data_dir=self.data_dir,
            labels=self.labels,
            grad_map_type=self.grad_map_type,
            selected_folds=[x for x in range(1, self.kfold + 1)],
            kfold=self.kfold,
            clip_to_min_cls_count=self.clip_to_min_cls_count,
            kfold_seed=self.kfold_seed,
            clip_seed=self.clip_seed,
        )

        self.clamp_img_values = clamp_img_values

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        self.val_test_augmentor = Augmentor(
            transforms_cls_inst=self.transforms,
            grad_map_type=self.grad_map_type,
            init_resize=self.init_resize,
            img_only_aug=False,
            shape_aug=False,
            preproc=True,
            clamp_img_values=self.clamp_img_values,
            train_mode=False,
            proc_device="cuda",
            target_device="cuda",
        )
        self.train_augmentor = Augmentor(
            transforms_cls_inst=self.transforms,
            grad_map_type=self.grad_map_type,
            init_resize=self.init_resize,
            img_only_aug=True,
            shape_aug=False,
            preproc=True,
            clamp_img_values=self.clamp_img_values,
            train_mode=True,
            proc_device="cuda",
            target_device="cuda",
        )

        self.train_dataset = self.dataset.get_subset(self.splits["train"])
        self.val_dataset = self.dataset.get_subset(self.splits["val"])
        self.test_dataset = self.dataset.get_subset(self.splits["test"])

    @property
    def type_classes(self):
        return self.dataset.type_classes

    def train_dataloader(self):
        return AugmentedDataLoader(
            DataLoader(
                self.train_dataset,
                batch_size=self.train_batch_size,
                shuffle=True,
                num_workers=self.n_workers,
                pin_memory=True if self.accelerator == "cuda" else False,
            ),
            self.train_augmentor,
        )

    def val_dataloader(self):
        return AugmentedDataLoader(
            DataLoader(
                self.val_dataset,
                batch_size=self.val_batch_size,
                shuffle=False,
                num_workers=self.n_workers,
                pin_memory=True if self.accelerator == "cuda" else False,
            ),
            self.val_test_augmentor,
        )

    def test_dataloader(self):
        return AugmentedDataLoader(
            DataLoader(
                self.test_dataset,
                batch_size=self.val_batch_size,
                shuffle=False,
                num_workers=self.n_workers,
                pin_memory=True if self.accelerator == "cuda" else False,
            ),
            self.val_test_augmentor,
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, dict):
            return {
                k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)
            }
        elif isinstance(batch, list):
            return [x.to(device) for x in batch if isinstance(x, torch.Tensor)]
        else:
            return batch.to(device) if isinstance(batch, torch.Tensor) else batch


if __name__ == "__main__":
    import lovely_tensors as lt
    from lovely_numpy import lo

    lt.monkey_patch()

    datasets_params = {
        "pannuke": {
            "data_dir": "/home/nsh010/P3/cellseg_notebooks/data/pannuke",
            "labels": {
                0: "background",
                1: "neoplastic",
                2: "inflammatory",
                3: "connective",
                4: "dead",
                5: "epithelial",
            },
        },
        "monusac": {
            "data_dir": "/home/nsh010/P3/cellseg_notebooks/data/monusac",
            "labels": {
                0: "background",
                1: "epithelial",
                2: "lymphocyte",
                3: "macrophage",
                4: "neutrophil",
            },
        },
        "combined_pm": {
            "data_dir": "/home/nsh010/P3/cellseg_notebooks/data/pannuke_monusac",
            "labels": {
                0: "background",
                1: "neoplastic",
                2: "lymphocyte",
                3: "connective",
                4: "dead",
                5: "epithelial",
                6: "macrophage",
                7: "neutrophil",
            },
        },
    }

    dataset_name = "pannuke"

    print(f"DATA MODULE TEST for {dataset_name}----------------------------")
    dm = CellDataModule(
        data_dir=datasets_params[dataset_name]["data_dir"],
        labels=datasets_params[dataset_name]["labels"],
        grad_map_type="cellpose",
        kfold=4,
        splits={"train": [1, 2], "val": [3], "test": [4]},
        resize_to=(224, 224),
        clip_to_min_cls_count=False,
        train_batch_size=32,
        val_batch_size=32,
        kfold_seed=42,
        clip_seed=42,
    )
    dm.setup()
    train_loader = dm.train_dataloader()
    print("Train Loader Length:", len(train_loader))
    print("Val Loader Length:", len(dm.val_dataloader()))
    print("Test Loader Length:", len(dm.test_dataloader()))

    for x in train_loader:
        if isinstance(x, dict):
            for k, v in x.items():
                print(f"{k}: {v}")
        else:
            for i in x:
                print(i)
        break

    print(f"DATASET TEST for {dataset_name}----------------------------")

    dataset = CellDataset(
        data_dir=datasets_params[dataset_name]["data_dir"],
        labels=datasets_params[dataset_name]["labels"],
        grad_map_type="cellpose",
        selected_folds=[1, 2, 3, 4],
        kfold=4,
        clip_to_min_cls_count=False,
        kfold_seed=42,
        clip_seed=42,
    )
    dataset_entry = dataset[0]

    print(f"Dataset length: {len(dataset)}")

    if isinstance(dataset_entry, dict):
        for k, v in dataset_entry.items():
            print(f"{k}: {lo(v)}")
    else:
        for i in dataset_entry:
            print(lo(i))
