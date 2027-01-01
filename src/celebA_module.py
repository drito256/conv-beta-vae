# -------------------------------------------------------------------------------------------------
# Data Loading of CelebA Dataset
# Author: Annabell Kassar
# Contribution: Loading of th CelebA dataset, building class structures
# Description: Loads the CelebA dataset
# -------------------------------------------------------------------------------------------------

from torchvision.datasets import CelebA
from torch.utils.data import DataLoader
from torchvision import transforms

CELEBA_PATH = "./data/celeba"
IMAGE_SIZE = 128
BATCH_SIZE = 64

class CelebADataModule:
    def __init__(self, download = False):
        self.transform = transforms.Compose([transforms.Resize(IMAGE_SIZE, antialias=True),
                                            transforms.CenterCrop(IMAGE_SIZE), # Crop such that we have a square
                                            transforms.ToTensor(),
                                            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]) # Normalize for uniform tensors [-1, 1] around 0

        self.train_dataset = CelebA(CELEBA_PATH, transform=self.transform, 
                                    split="train", download=download)
        self.val_dataset = CelebA(CELEBA_PATH, transform=self.transform, 
                                    split="valid", download=download)
        self.test_dataset = CelebA(CELEBA_PATH, transform=self.transform,
                                split="test", download=download)

    def train_loader(self) -> DataLoader:
        return DataLoader(dataset=self.train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    def val_loader(self) -> DataLoader:
        return DataLoader(dataset=self.val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    def test_loader(self) -> DataLoader:
        return DataLoader(dataset=self.test_dataset, batch_size=BATCH_SIZE, shuffle=False)
