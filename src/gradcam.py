"""Grad-CAM helper shared by evaluate.py and app.py."""
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def gradcam_overlay(model: torch.nn.Module, input_tensor: torch.Tensor, rgb: np.ndarray, class_idx: int) -> np.ndarray:
    """Return an RGB uint8 heatmap overlay.

    input_tensor: normalized tensor of shape (1, 3, H, W)
    rgb: original image as float array in [0, 1], shape (H, W, 3)
    """
    model.eval()
    with GradCAM(model=model, target_layers=[model.features[-1]]) as cam:
        mask = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(class_idx)])[0]
    return show_cam_on_image(rgb.astype(np.float32), mask, use_rgb=True)
