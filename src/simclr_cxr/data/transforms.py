"""SimCLR two-view augmentations and evaluation transforms."""

from torchvision import transforms as T

MEAN, STD = (0.5,), (0.5,)
VARIANTS = ("scratch", "library")


class SimCLRTransform:
    """Returns two independently augmented views of the same image (X-ray-tuned)."""

    def __init__(self, size: int = 64):
        self.transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.35, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])

    def __call__(self, img):
        return self.transform(img), self.transform(img)


def eval_transform():
    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def get_transforms(variant: str, size: int = 64):
    """(two-view contrastive transform, eval transform) for a model variant.

    "scratch": the X-ray-tuned augmentations above.
    "library": the `simclr` package's TransformsSimCLR defaults (no normalization).
    """
    if variant == "scratch":
        return SimCLRTransform(size), eval_transform()
    if variant == "library":
        from simclr.modules.transformations import TransformsSimCLR
        tf = TransformsSimCLR(size=size)
        return tf, tf.test_transform
    raise ValueError(f"unknown variant: {variant!r}, expected one of {VARIANTS}")
