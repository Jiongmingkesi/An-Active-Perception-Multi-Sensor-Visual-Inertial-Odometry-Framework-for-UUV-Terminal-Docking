# -*- coding: utf-8 -*-
"""Luminance-level classifier used as a prior for adaptive lamp-array segmentation."""
import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHT_PATH = os.path.join(_THIS_DIR, "brightness_level_model.pth")

# Forced CPU by default for deterministic, GIL-friendly inference on the main thread.
# Switch to CUDA if desired: DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu")
INPUT_SIZE = (480, 640)


class SimpleBrightnessNet(nn.Module):
    def __init__(self, num_classes=4):
        super(SimpleBrightnessNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


_model_instance = None

_preprocess = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model():
    """Load the brightness network once (singleton)."""
    global _model_instance
    if _model_instance is None:
        print("Loading brightness model: {} ...".format(WEIGHT_PATH))
        model = SimpleBrightnessNet(num_classes=4).to(DEVICE)
        try:
            state_dict = torch.load(WEIGHT_PATH, map_location=DEVICE)
            model.load_state_dict(state_dict)
            model.eval()
            _model_instance = model
            print("Brightness model loaded.")
        except Exception as e:
            print("[error] Failed to load brightness model: {}".format(e))
            _model_instance = None
    return _model_instance


def predict_brightness(img_bgr):
    """
    Args:
        img_bgr: OpenCV BGR image (numpy array)
    Returns:
        Predicted luminance class index in {0, 1, 2, 3}.
    """
    if img_bgr is None:
        print("[warning] Empty image passed to brightness predictor.")
        return 0

    model = load_model()
    if model is None:
        return 0

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    input_tensor = _preprocess(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        _, predicted_idx = torch.max(probabilities, 1)

    return predicted_idx.item()
