
"""
stroke_inference.py

Load notebook-trained StrokeEnsemble models and run prediction + Grad-CAM.

Memory-conscious implementation for CPU-constrained environments.
Research prototype: not a medical device.
"""

from __future__ import annotations

import gc
import json
import logging

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import models


logger = logging.getLogger("stroke.inference")

CLASS_NAMES = ["Normal", "Stroke"]

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


# ---------------------------------------------------------
# CPU OPTIMIZATION
# ---------------------------------------------------------

def configure_cpu_threads(num_threads=1):
    """
    Limit PyTorch CPU threads to reduce memory pressure.
    Call once during application startup, before inference.
    """
    try:
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(1)
        logger.info("PyTorch CPU threads configured: %s", num_threads)
    except RuntimeError:
        logger.warning("PyTorch thread configuration already initialized")


# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------

def crop_brain(a, cache_size, thr=15, margin=0.04):
    """Same crop as training: remove black borders and centre brain."""

    h, w = a.shape

    border = np.concatenate([
        a[0],
        a[-1],
        a[:, 0],
        a[:, -1]
    ])

    if np.median(border) > 90:
        box = (0, 0, w, h)

    else:
        mask = a > thr

        rows = np.where(mask.sum(1) >= 3)[0]
        cols = np.where(mask.sum(0) >= 3)[0]

        if len(rows) == 0 or len(cols) == 0:
            box = (0, 0, w, h)

        else:
            r0 = rows[0]
            r1 = rows[-1] + 1
            c0 = cols[0]
            c1 = cols[-1] + 1

            if (r1 - r0) * (c1 - c0) < 0.25 * h * w:
                box = (0, 0, w, h)

            else:
                mr = int(margin * (r1 - r0))
                mc = int(margin * (c1 - c0))

                box = (
                    max(0, c0 - mc),
                    max(0, r0 - mr),
                    min(w, c1 + mc),
                    min(h, r1 + mr)
                )

    cropped = a[
        box[1]:box[3],
        box[0]:box[2]
    ]

    size = max(cropped.shape)

    canvas = np.zeros(
        (size, size),
        dtype=np.uint8
    )

    oy = (size - cropped.shape[0]) // 2
    ox = (size - cropped.shape[1]) // 2

    canvas[
        oy:oy + cropped.shape[0],
        ox:ox + cropped.shape[1]
    ] = cropped

    resized = Image.fromarray(canvas).resize(
        (cache_size, cache_size),
        Image.LANCZOS
    )

    return np.asarray(resized)


# ---------------------------------------------------------
# MODEL ARCHITECTURE
# ---------------------------------------------------------

def build_net(arch):
    """Build torchvision model with two-class output."""

    if arch == "efficientnet_b0":

        net = models.efficientnet_b0(weights=None)

        net.classifier[1] = nn.Linear(
            net.classifier[1].in_features,
            2
        )

        cam = net.features[-1]

    elif arch == "resnet50":

        net = models.resnet50(weights=None)

        net.fc = nn.Linear(
            net.fc.in_features,
            2
        )

        cam = net.layer4[-1]

    elif arch == "vgg16":

        net = models.vgg16(weights=None)

        net.classifier[6] = nn.Linear(
            net.classifier[6].in_features,
            2
        )

        cam = net.features[28]

    elif arch == "mobilenet_v3_large":

        net = models.mobilenet_v3_large(weights=None)

        net.classifier[3] = nn.Linear(
            net.classifier[3].in_features,
            2
        )

        cam = net.features[-1]

    elif arch == "densenet121":

        net = models.densenet121(weights=None)

        net.classifier = nn.Linear(
            net.classifier.in_features,
            2
        )

        cam = net.features.denseblock4

    else:
        raise ValueError(
            f"Unknown architecture: {arch}"
        )

    return net, cam


# ---------------------------------------------------------
# ENSEMBLE MODEL
# ---------------------------------------------------------

class StrokeEnsemble:
    """
    One modality (CT or MRI).

    All seeds are loaded once and predictions are averaged.
    """

    def __init__(self, h5_path, device=None):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        with h5py.File(h5_path, "r") as f:

            attrs = f.attrs

            self.arch = str(attrs["arch"])
            self.modality = str(attrs["modality"])
            self.size = int(attrs["input_size"])

            self.cache_scale = float(
                attrs["cache_scale"]
            )

            self.threshold = float(
                attrs["threshold"]
            )

            self.seeds = [
                int(s) for s in attrs["seeds"]
            ]

            self.metrics = json.loads(
                str(attrs["test_metrics_json"])
            )

            self.nets = []
            self.cam_layers = []

            for seed in self.seeds:

                net, cam = build_net(self.arch)

                group = f[f"seed_{seed}"]

                state_dict = {
                    key: torch.as_tensor(
                        np.asarray(group[key][()])
                    )
                    for key in group.keys()
                }

                net.load_state_dict(state_dict)

                del state_dict

                net.to(self.device)
                net.eval()

                self.nets.append(net)
                self.cam_layers.append(cam)

        logger.info(
            "%s ensemble loaded: arch=%s seeds=%d device=%s",
            self.modality,
            self.arch,
            len(self.nets),
            self.device
        )

    # -----------------------------------------------------
    # PREPROCESS
    # -----------------------------------------------------

    def preprocess(self, img):
        """
        PIL image/path -> normalized tensor and grayscale image.
        """

        if isinstance(img, (str, bytes)) or hasattr(
            img, "__fspath__"
        ):
            with Image.open(img) as opened:
                img = opened.copy()

        gray_array = np.asarray(
            img.convert("L")
        )

        cropped = crop_brain(
            gray_array,
            int(self.size * self.cache_scale)
        )

        tensor = torch.from_numpy(
            np.array(cropped, copy=True)
        ).unsqueeze(0).unsqueeze(0).float() / 255.0

        tensor = F.interpolate(
            tensor,
            size=(self.size, self.size),
            mode="bilinear",
            antialias=True,
            align_corners=False
        )[0]

        x = (
            tensor.expand(3, -1, -1) - MEAN
        ) / STD

        gray = tensor[0].numpy().copy()

        return x.contiguous(), gray

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    @torch.inference_mode()
    def predict(self, img):

        x, gray = self.preprocess(img)

        x = x.unsqueeze(0).to(self.device)

        probabilities = []

        for net in self.nets:

            logits = net(x)

            probability = torch.softmax(
                logits.float(),
                dim=1
            )[0].cpu().numpy()

            probabilities.append(probability)

            del logits, probability

        probs = np.stack(probabilities)

        p = probs.mean(axis=0)

        label = int(
            p[1] >= self.threshold
        )

        confidence = float(
            p[1] if label == 1 else 1 - p[1]
        )

        result = {
            "modality": self.modality,
            "label": CLASS_NAMES[label],
            "label_id": label,
            "p_stroke": float(p[1]),
            "threshold": self.threshold,
            "confidence": confidence,
            "per_seed_p_stroke": [
                float(q[1]) for q in probs
            ]
        }

        del x, gray, probs, p

        return result

    # -----------------------------------------------------
    # MEMORY-EFFICIENT GRAD-CAM
    # -----------------------------------------------------

    def gradcam(self, img, target=None):
        """
        Sequential Grad-CAM over ensemble seeds.

        Uses autograd.grad to avoid accumulating parameter gradients.
        """

        x, gray = self.preprocess(img)

        x = x.unsqueeze(0).to(self.device)

        # First calculate ensemble prediction.
        probabilities = []

        with torch.inference_mode(False):
            with torch.no_grad():

                for net in self.nets:

                    logits = net(x)

                    probability = torch.softmax(
                        logits.float(),
                        dim=1
                    )[0].cpu().numpy()

                    probabilities.append(
                        probability.copy()
                    )

                    del logits, probability

        probs = np.stack(probabilities)

        p = probs.mean(axis=0)

        label = int(
            p[1] >= self.threshold
        )

        confidence = float(
            p[1] if label == 1 else 1 - p[1]
        )

        p_stroke = float(p[1])

        per_seed = [
            float(q[1]) for q in probs
        ]

        cls = (
            label if target is None else int(target)
        )

        if cls not in (0, 1):
            raise ValueError("target must be 0 or 1")

        del probs, p

        cams_sum = None

        # Sequential processing: one seed at a time.
        for net, layer in zip(
            self.nets,
            self.cam_layers
        ):

            store = {}

            def forward_hook(module, inputs, output):
                store["activation"] = output

            hook = layer.register_forward_hook(
                forward_hook
            )

            try:

                net.zero_grad(set_to_none=True)

                with torch.enable_grad():

                    logits = net(x)

                    activation = store["activation"]

                    gradient = torch.autograd.grad(
                        outputs=logits[0, cls],
                        inputs=activation,
                        retain_graph=False,
                        create_graph=False
                    )[0]

                    weights = gradient.mean(
                        dim=(2, 3),
                        keepdim=True
                    )

                    cam_tensor = F.relu(
                        (weights * activation).sum(
                            dim=1,
                            keepdim=True
                        )
                    )

                    cam_tensor = F.interpolate(
                        cam_tensor,
                        size=(self.size, self.size),
                        mode="bilinear",
                        align_corners=False
                    )[0, 0]

                    cam_tensor = (
                        cam_tensor - cam_tensor.min()
                    )

                    cam_tensor = cam_tensor / (
                        cam_tensor.max() + 1e-8
                    )

                    cam_array = (
                        cam_tensor.detach()
                        .cpu()
                        .numpy()
                        .copy()
                    )

                    if cams_sum is None:
                        cams_sum = cam_array.copy()
                    else:
                        cams_sum += cam_array

            finally:

                hook.remove()

                net.zero_grad(set_to_none=True)

                store.clear()

                # Explicitly release references.
                for variable in (
                    "logits",
                    "activation",
                    "gradient",
                    "weights",
                    "cam_tensor",
                    "cam_array"
                ):
                    if variable in locals():
                        del locals()[variable]

                gc.collect()

        # Average seed CAMs.
        cam = cams_sum / max(len(self.nets), 1)

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        result = {
            "modality": self.modality,
            "label": CLASS_NAMES[label],
            "label_id": label,
            "p_stroke": p_stroke,
            "threshold": self.threshold,
            "confidence": confidence,
            "per_seed_p_stroke": per_seed,
            "cam": cam,
            "gray": gray,
            "cam_class": CLASS_NAMES[cls]
        }

        del x, cams_sum

        gc.collect()

        return result


# ---------------------------------------------------------
# OVERLAY
# ---------------------------------------------------------

def overlay(gray, cam, alpha_max=0.6):
    """
    Heatmap blended over grayscale image.
    """

    import matplotlib

    heat = matplotlib.colormaps["jet"](
        cam
    )[..., :3]

    mask = (
        gray > 0.04
    ).astype(np.float32)

    alpha = (
        alpha_max
        * np.clip(cam, 0, 1) ** 0.9
        * mask
    )[..., None]

    base = np.repeat(
        gray[..., None],
        3,
        axis=2
    )

    return np.clip(
        base * (1 - alpha) + heat * alpha,
        0,
        1
    )
