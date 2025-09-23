import albumentations as A

def get_transforms():
    # train augmentations
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
    ])

    # valid augmentations (None)
    val_transform = A.Compose([
    ])

    return train_transform, val_transform