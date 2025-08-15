from transformers import MPNetTokenizer
from torch.utils.data import Dataset
from PIL import Image
import torch
import pandas as pd
import os


class MultimodalDataset(Dataset):
    def __init__(self, text_file_path, image_dir, max_length=512, transform=None):
        # Initialize text dataset (AnamnesysDataset)
        self.text_data = pd.read_csv(text_file_path)
        self.tokenizer = MPNetTokenizer.from_pretrained("microsoft/mpnet-base")
        self.max_length = max_length
        self.label_map = {
            label: idx for idx, label in enumerate(self.text_data["class"].unique())
        }
        self.labels = self.text_data["class"].map(self.label_map)
        self.image_filenames = self.text_data["filename"]

        # Initialize image dataset (SkinImageDataset)
        self.image_dir = image_dir
        self.transform = transform
        self.label_to_idx = {"DA": 0, "Non-DA": 1}

    def __len__(self):
        # Assuming both datasets (text and image) have the same length
        return len(self.text_data)

    def __getitem__(self, idx):
        # Get the input text and label from text dataset
        text = self.text_data.iloc[idx]["input_text"]
        label = self.labels.iloc[idx]

        # Tokenize the text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Extract input_ids and attention_mask
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Get the image and label from the image dataset
        filename = self.image_filenames.iloc[idx]
        filename = filename.strip().strip("'\"").replace(" ", "-")
        img_path = os.path.join(self.image_dir, filename + ".jpg")
        # img_path = f"{self.image_dir}/{self.image_filenames.iloc[idx]}.jpg"

        if not os.path.exists(img_path):
            print(img_path)
#            return {
#                "filename": self.image_filenames.iloc[idx],
#                "input_ids": input_ids,
#                "attention_mask": attention_mask,
#                "image": None,
#                "labels": torch.tensor(label, dtype=torch.long),
#            }

        image = Image.open(img_path).convert("RGB")

        # Apply image transformations (if any)
        if self.transform:
            image = self.transform(image)

        # Return the combined data (text and image)
        return {
            "filename": self.image_filenames.iloc[idx],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image": image,
            "labels": torch.tensor(label, dtype=torch.long),
        }


class AnamnesysDataset(Dataset):
    def __init__(self, file_path, max_length=512):
        # Load the dataset
        self.data = pd.read_csv(file_path)
        self.tokenizer = MPNetTokenizer.from_pretrained("microsoft/mpnet-base")
        self.max_length = max_length

        # Map labels to integers
        self.label_map = {
            label: idx for idx, label in enumerate(self.data["class"].unique())
        }
        self.labels = self.data["class"].map(self.label_map)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Get the input text and label
        text = self.data.iloc[idx]["input_text"]
        label = self.labels.iloc[idx]

        # Tokenize the input text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Extract input_ids and attention_mask
        input_ids = encoding["input_ids"].squeeze(0)  # Remove batch dimension
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.long),
        }


class SkinImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images, self.labels = [], []
        self.label_to_idx = {"DA": 0, "Non-DA": 1}  # Assign class indices explicitly

        for label in ["DA", "Non-DA"]:  # Iterate through fixed class names
            label_dir = os.path.join(root_dir, label)
            if os.path.isdir(label_dir):
                for img_name in os.listdir(label_dir):
                    img_path = os.path.join(label_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(self.label_to_idx[label])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label