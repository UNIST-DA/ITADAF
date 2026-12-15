"""Image dataset, transforms and label encoding shared by all datasets."""
import cv2
import numpy as np
import torch
from sklearn.preprocessing import label_binarize
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(image_size, rotation=None):
    """ToTensor -> Resize -> RandomRotation (training only) -> ImageNet normalisation."""
    steps = [transforms.ToTensor(), transforms.Resize((image_size, image_size))]
    if rotation is not None:
        steps.append(transforms.RandomRotation(degrees=rotation))
    steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


class ImageDataset(Dataset):
    """Images listed in a DataFrame.

    Thyroid rows carry the five binary label columns (right-eye images are mirrored);
    other datasets carry a class index in `label`, returned one-hot encoded.
    """

    def __init__(self, df, transform, task):
        self.transform = transform
        self.mirror_right = task.is_thyroid
        if task.is_thyroid:
            self.paths = df.iloc[:, 0].values
            self.labels = df[list(task.label_columns)].values.astype(np.float32)
        else:
            self.paths = df['path'].values
            labels = df['label'].values.astype(np.int32)
            self.labels = np.zeros((len(labels), task.num_classes), dtype=np.float32)
            self.labels[np.arange(len(labels)), labels] = 1.0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        image = cv2.cvtColor(cv2.imread(self.paths[idx]), cv2.COLOR_BGR2RGB)
        if self.mirror_right and 'right' in self.paths[idx]:
            image = cv2.flip(image, 1)
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.from_numpy(self.labels[idx].copy())


def encode_labels(labels, task):
    """Split a label batch into (class indices, one-hot float targets) for the current task."""
    if task.is_thyroid:
        index = labels[:, task.label_idx].clone().detach()
        one_hot = label_binarize(labels[:, task.label_idx].unsqueeze(1), classes=[0, 1, 2])
        return index, torch.as_tensor(one_hot[:, :-1], dtype=torch.float32)
    return torch.argmax(labels, dim=1).clone().detach(), labels.float()
