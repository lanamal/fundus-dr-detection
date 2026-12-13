from src.data.preprocessing import apply_preprocessing
import glob
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def build_path_map(data_dir: str, dataset_name: str) -> dict:
    """
    Rekurzivno pronalazi sve slike u data_dir i mapira ID -> puna putanja.
    - Za 'kaggle': ključ je ime fajla bez ekstenzije (id_code).
    - Za 'ddr': ključ je puno ime fajla sa ekstenzijom (filename).
    """
    all_files = glob.glob(os.path.join(data_dir, "**", "*.*"), recursive=True)
    img_files = [p for p in all_files if p.lower().endswith(IMAGE_EXTENSIONS)]

    if len(img_files) == 0:
        raise FileNotFoundError(
            f"Nije pronađena nijedna slika u '{data_dir}'. Provjeri putanju!"
        )

    if dataset_name.lower() == "kaggle":
        return {os.path.splitext(os.path.basename(p))[0]: p for p in img_files}
    elif dataset_name.lower() == "ddr":
        return {os.path.basename(p): p for p in img_files}
    else:
        raise ValueError(f"Nepoznat dataset: {dataset_name}")


def load_class_weights(csv_path: str, dataset_name: str) -> list:
    df = pd.read_csv(csv_path)
    col = "Kaggle_Weight" if dataset_name.lower() == "kaggle" else "DDR_Weight"
    return df[col].astype(float).tolist()


def get_transforms(img_size: int = 224):
    # Augmentacija ISKLJUČIVO na trening skupu
    train_tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-15, 15),
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.5
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    val_tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    return train_tf, val_tf


class RetinopathyDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        id_col: str,
        path_map: dict,
        transform=None,
        preprocessing: str = "none",
        crop_borders: bool = False,
        img_size: int = 224,
    ):
        self.df = df.reset_index(drop=True)
        self.id_col = id_col
        self.path_map = path_map
        self.transform = transform
        self.preprocessing = preprocessing
        self.crop_borders = crop_borders
        self.img_size = img_size

        missing = [k for k in self.df[self.id_col] if k not in self.path_map]
        if missing:
            raise FileNotFoundError(
                f"Nedostaje {len(missing)} slika na disku (npr. {missing[:3]})."
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.path_map[row[self.id_col]]
        label = int(row["diagnosis"])

        with Image.open(img_path) as img:
            image = np.array(img.convert("RGB"))

        if self.crop_borders or self.preprocessing != "none":
            image = apply_preprocessing(
                image,
                method=self.preprocessing,
                crop_borders=self.crop_borders,
                target_size=self.img_size,
            )

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, torch.tensor(label, dtype=torch.long)


def create_dataloaders(
    splits_df: pd.DataFrame,
    id_col: str,
    path_map: dict,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    use_weighted_sampler: bool = False,
    class_weights: list = None,
    preprocessing: str = "none",
    crop_borders: bool = False,
):
    train_tf, val_tf = get_transforms(img_size=img_size)

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    train_ds = RetinopathyDataset(
        train_df, id_col, path_map, transform=train_tf,
        preprocessing=preprocessing, crop_borders=crop_borders, img_size=img_size
    )
    val_ds = RetinopathyDataset(
        val_df, id_col, path_map, transform=val_tf,
        preprocessing=preprocessing, crop_borders=crop_borders, img_size=img_size
    )
    test_ds = RetinopathyDataset(
        test_df, id_col, path_map, transform=val_tf,
        preprocessing=preprocessing, crop_borders=crop_borders, img_size=img_size
    )

    if use_weighted_sampler:
        if class_weights is None:
            raise ValueError("Za WeightedRandomSampler je potrebno proslijediti class_weights.")
        sample_weights = [class_weights[int(lbl)] for lbl in train_df["diagnosis"]]
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader