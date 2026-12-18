from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from leaf_disease.data import IMAGENET_MEAN, IMAGENET_STD


def _unnormalize(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().clone()
    for channel, (mean, std) in enumerate(zip(IMAGENET_MEAN, IMAGENET_STD)):
        image[channel] = image[channel] * std + mean
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return image


def generate_gradcam_overlay(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    output_path: Path,
    class_index: int,
) -> Optional[Path]:
    target_layer = model.encoder.get_gradcam_layer() if hasattr(model, "encoder") else None
    if target_layer is None:
        return None

    activations = {}
    gradients = {}

    def forward_hook(_, __, output):
        activations["value"] = output.detach()

    def backward_hook(_, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    try:
        with torch.enable_grad():
            model.eval()
            tensor = input_tensor.clone().requires_grad_(True)
            logits, _ = model(tensor)
            score = logits[:, class_index].sum()
            model.zero_grad()
            score.backward()

        if "value" not in activations or "value" not in gradients:
            return None

        acts = activations["value"]
        grads = gradients["value"]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        heatmap = Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8)).resize(
            (input_tensor.shape[-1], input_tensor.shape[-2]),
            resample=Image.BILINEAR,
        )
        heatmap_arr = np.array(heatmap).astype(np.float32) / 255.0

        base_image = (_unnormalize(input_tensor.squeeze(0)) * 255).astype(np.uint8)
        overlay = np.zeros_like(base_image, dtype=np.float32)
        overlay[..., 0] = heatmap_arr * 255
        overlay[..., 1] = heatmap_arr * 128

        blended = (0.65 * base_image.astype(np.float32) + 0.35 * overlay).clip(0, 255).astype(np.uint8)
        Image.fromarray(blended).save(output_path)
        return output_path
    except Exception:
        return None
    finally:
        handle_f.remove()
        handle_b.remove()
