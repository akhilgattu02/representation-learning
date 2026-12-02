"""PneumoniaMNIST chest X-ray dataset and LightningDataModule."""

import lightning as L
from medmnist import PneumoniaMNIST
from torch.utils.data import DataLoader, Dataset

from .transforms import get_transforms

CLASS_NAMES = ["normal", "pneumonia"]


class XRayDataset(Dataset):
    """Wraps a MedMNIST split, yielding (transformed image, int label)."""

    def __init__(self, split: str, root: str, size: int, transform):
        self.ds = PneumoniaMNIST(split=split, root=root, size=size, download=True)
        self.transform = transform

    @property
    def labels(self) -> list[int]:
        return [int(l[0]) for l in self.ds.labels]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]  # PIL image, np.array([label])
        return self.transform(img), int(label[0])


class XRayDataModule(L.LightningDataModule):
    """contrastive=True yields two-view batches for every split (SimCLR pretraining);
    contrastive=False yields single eval-transformed images (linear probe)."""

    def __init__(self, root="data", size=64, batch_size=256, num_workers=0, contrastive=True,
                 variant="scratch"):
        super().__init__()
        self.root, self.size = root, size
        self.batch_size, self.num_workers = batch_size, num_workers
        self.contrastive = contrastive
        self.variant = variant

    def setup(self, stage=None):
        two_view_tf, eval_tf = get_transforms(self.variant, self.size)
        tf = two_view_tf if self.contrastive else eval_tf
        self.train_ds = XRayDataset("train", self.root, self.size, tf)
        self.val_ds = XRayDataset("val", self.root, self.size, tf)
        self.test_ds = XRayDataset("test", self.root, self.size, tf)

    def _loader(self, ds, shuffle, drop_last=False):
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, drop_last=drop_last,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader(self.train_ds, shuffle=True, drop_last=self.contrastive)

    def val_dataloader(self):
        return self._loader(self.val_ds, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test_ds, shuffle=False)
