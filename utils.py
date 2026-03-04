import os  # File system operations
import argparse  # Command-line argument parsing
import re  # Regular expressions for text cleaning
import time  # Timing utilities
from tqdm import tqdm  # Progress bars
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

import torchvision
from torchvision import transforms, models
import transformers as ppb
from torchvision.models import ResNet50_Weights
from transformers import BertTokenizer, BertModel, DistilBertModel, DistilBertTokenizer
from transformers import AutoModel, AutoTokenizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from IPython.display import display, HTML
from io import BytesIO
import base64
import torch.nn.functional as F
# Pretrained weights for different backbone models
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    ViT_B_16_Weights, ViT_L_16_Weights,
    EfficientNet_B0_Weights, EfficientNet_B4_Weights,
    ConvNeXt_Tiny_Weights, ConvNeXt_Base_Weights
)
from torchvision.models import DenseNet121_Weights, DenseNet169_Weights, DenseNet201_Weights

import wandb  # For experiment tracking
from torch.optim.lr_scheduler import ReduceLROnPlateau, ExponentialLR
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

from data_loader import GarbageImageTextDataset  # Custom dataset class


def build_data_loader(data_dir, batch_size, num_workers, transform_for, tokenizer_name, max_len):
    """
    Builds a PyTorch DataLoader for training, validation, or testing.
    Applies appropriate image transforms and tokenizes text.
    """
    # ---- Define transforms ----
    if transform_for == "train":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    elif transform_for in ["val", "test"]:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    # ---- Initialize tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # ---- Create dataset ----
    dataset = GarbageImageTextDataset(base_dir=data_dir, transform=transform,
                                      tokenizer=tokenizer, max_len=max_len)

    # ---- Create DataLoader ----
    
    if transform_for == "train":
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    elif transform_for in ["val", "test"]:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


    return dataset, loader


def train_one_epoch(image_model, text_model, fusion_model, loader, optimizer, criterion, device):
    """
    Trains the models for one epoch and returns average loss and accuracy.
    """
    image_model.train()
    text_model.train()
    fusion_model.train()

    total_loss, correct, total = 0, 0, 0

    for batch_idx, batch in enumerate(loader, start=1):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        # Forward pass through image, text, and fusion models
        img_feat = image_model(images)
        txt_feat = text_model(input_ids, attention_mask)
        outputs = fusion_model(img_feat, txt_feat)

        # Compute loss and backpropagate
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if batch_idx % 20 == 0:  # Print batch-level loss every 20 batches
            print(f"Batch [{batch_idx}/{len(loader)}] Loss: {loss.item():.4f}", flush=True)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def validate(image_model, text_model, fusion_model, loader, criterion, device):
    """
    Evaluates models on validation or test data.
    Returns average loss and accuracy.
    """
    image_model.eval()
    text_model.eval()
    fusion_model.eval()

    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            img_feat = image_model(images)
            txt_feat = text_model(input_ids, attention_mask)
            outputs = fusion_model(img_feat, txt_feat)

            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, plots_dir):
    """
    Plots and saves loss & accuracy curves for training visualization.
    """
    # Loss curve
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "loss_curve.png"))
    plt.close()

    # Accuracy curve
    plt.figure()
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "accuracy_curve.png"))
    plt.close()

    print(f"Plots saved to {plots_dir}")


def evaluate(image_model, text_model, fusion_model, loader, device, num_classes, criterion):
    """
    Computes predictions, probabilities, accuracy, class-wise accuracy,
    and confusion matrix for the given dataset.
    """
    image_model.eval()
    text_model.eval()
    fusion_model.eval()
    total_loss, total = 0, 0

    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            img_feat = image_model(images)
            txt_feat = text_model(input_ids, attention_mask)
            outputs = fusion_model(img_feat, txt_feat)

            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            total += labels.size(0)

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    overall_acc = (all_preds == all_labels).mean()  # Overall accuracy
    cm = confusion_matrix(all_labels, all_preds)  # Confusion matrix
    class_acc = cm.diagonal() / cm.sum(axis=1)    # Class-wise accuracy
    avg_test_loss = total_loss / total

    return overall_acc, class_acc, cm, all_labels, all_probs, avg_test_loss


def plot_confusion_matrix(cm, class_names, save_path):
    """
    Plots and saves the confusion matrix.
    """
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_roc_auc(all_labels, all_probs, num_classes, class_names, save_path):
    """
    Plots ROC curves and computes AUC for each class.

    Args:
        all_labels (array): Ground truth labels
        all_probs (array): Predicted probabilities
        num_classes (int): Number of classes
        class_names (list): Class names
        save_path (str): Path to save figure
    """
    labels_bin = label_binarize(all_labels, classes=list(range(num_classes)))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()