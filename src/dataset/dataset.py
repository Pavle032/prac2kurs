"""Загрузка и предобработка данных PneumoniaMNIST (MedMNIST)."""
import medmnist
from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def get_dataloaders(cfg: dict):
    """Возвращает (train_loader, val_loader, test_loader, n_classes, class_names)."""
    info = INFO[cfg["data_flag"]]
    n_classes = len(info["label"])
    class_names = [info["label"][str(i)] for i in range(n_classes)]
    DataClass = getattr(medmnist, info["python_class"])

    train_tf, eval_tf = get_transforms(cfg["img_size"])
    kw = dict(download=True, size=cfg["img_size"], as_rgb=False)

    train_ds = DataClass(split="train", transform=train_tf, **kw)
    val_ds = DataClass(split="val", transform=eval_tf, **kw)
    test_ds = DataClass(split="test", transform=eval_tf, **kw)

    dl = lambda ds, sh: DataLoader(ds, batch_size=cfg["batch_size"], shuffle=sh,
                                   num_workers=cfg["num_workers"], pin_memory=True)
    return dl(train_ds, True), dl(val_ds, False), dl(test_ds, False), n_classes, class_names
