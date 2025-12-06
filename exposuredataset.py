#!/usr/bin/env python3
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import matplotlib.pyplot as plt

class ExposureDataset(Dataset):
    def __init__(self, input_dir, gt_dir, transform=None):
        self.input_dir = input_dir
        self.gt_dir = gt_dir
        self.transform = transform

        # Store all input filenames
        self.input_files = sorted([
            file for file in os.listdir(input_dir) 
            if file.lower().endswith((".jpg"))
        ])

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, input_idx):
        # get input filename
        input_name = self.input_files[input_idx]
        input_path = os.path.join(self.input_dir, input_name)

        # get ground truth filename
        name_no_ext = input_name.rsplit(".", 1)[0] # remove .jpg
        gt_base = "_".join(name_no_ext.split("_")[:-1]) # remove exposure count to get base name
        gt_name = gt_base + ".jpg" # add back .jpg (all of them are .jpg)
        gt_path = os.path.join(self.gt_dir, gt_name)

        # load images as RGB
        input = Image.open(input_path).convert("RGB")
        gt = Image.open(gt_path).convert("RGB")

        # do transforms if transforms
        if self.transform:
            input = self.transform(input)
            gt = self.transform(gt)

        return input, gt

if __name__ == "__main__":
    ### Tests if database works correctly
    transform = T.Compose([
        T.Resize((256, 256)),
    ])

    print("INITIALIZING DATASET")
    dataset = ExposureDataset(
        input_dir=os.path.join(os.getcwd(), "images/Training/INPUT_IMAGES"),
        gt_dir=os.path.join(os.getcwd(), "images/Training/GT_IMAGES"),
        transform=None  # using None first to validate images
    )

    # Pick 6 samples in range 0-30
    print("PRINTING DATASET IMAGES")
    for i in range(0, 30, 5):
        # Get samples
        input, gt = dataset[i] 

        # Get file names
        print("Input filename:", dataset.input_files[i])
        print("GT filename:", "_".join(dataset.input_files[i].split("_")[:-1]) + ".jpg")

        # Show images
        fig, axs = plt.subplots(1, 2)
        axs[0].imshow(input)
        axs[0].set_title("Input")
        axs[1].imshow(gt)
        axs[1].set_title("GT")
        plt.show()
