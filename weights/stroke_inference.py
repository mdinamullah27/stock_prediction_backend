"""stroke_inference.py - load the .h5 weights written by notebook 1 and run prediction + Grad-CAM.

Usable from the test notebook and from a website back end (Flask / FastAPI / Gradio / Streamlit).
Research prototype: not a medical device.
"""
import json
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

CLASS_NAMES = ['Normal', 'Stroke']
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def crop_brain(a, cache_size, thr=15, margin=0.04):
    """Same crop as in training: remove black borders, centre the head in a square canvas."""
    h, w = a.shape
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 90:
        box = (0, 0, w, h)
    else:
        m = a > thr
        rows = np.where(m.sum(1) >= 3)[0]
        cols = np.where(m.sum(0) >= 3)[0]
        if len(rows) == 0 or len(cols) == 0:
            box = (0, 0, w, h)
        else:
            r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            if (r1 - r0) * (c1 - c0) < 0.25 * h * w:
                box = (0, 0, w, h)
            else:
                mr, mc = int(margin * (r1 - r0)), int(margin * (c1 - c0))
                box = (max(0, c0 - mc), max(0, r0 - mr), min(w, c1 + mc), min(h, r1 + mr))
    c = a[box[1]:box[3], box[0]:box[2]]
    s = max(c.shape)
    canvas = np.zeros((s, s), dtype=np.uint8)
    oy, ox = (s - c.shape[0]) // 2, (s - c.shape[1]) // 2
    canvas[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return np.asarray(Image.fromarray(canvas).resize((cache_size, cache_size), Image.LANCZOS))


def build_net(arch):
    """torchvision network with a 2-class output layer (no download: weights come from the .h5 file)."""
    if arch == 'efficientnet_b0':
        net = models.efficientnet_b0(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        cam = net.features[-1]
    elif arch == 'resnet50':
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        cam = net.layer4[-1]
    elif arch == 'vgg16':
        net = models.vgg16(weights=None)
        net.classifier[6] = nn.Linear(net.classifier[6].in_features, 2)
        cam = net.features[28]
    elif arch == 'mobilenet_v3_large':
        net = models.mobilenet_v3_large(weights=None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 2)
        cam = net.features[-1]
    elif arch == 'densenet121':
        net = models.densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, 2)
        cam = net.features.denseblock4
    else:
        raise ValueError(f'unknown architecture: {arch}')
    return net, cam


class StrokeEnsemble:
    """One modality (CT or MRI): all seeds stored in one .h5 file, averaged at prediction time."""

    def __init__(self, h5_path, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        with h5py.File(h5_path, 'r') as f:
            a = f.attrs
            self.arch = str(a['arch'])
            self.modality = str(a['modality'])
            self.size = int(a['input_size'])
            self.cache_scale = float(a['cache_scale'])
            self.threshold = float(a['threshold'])
            self.seeds = [int(s) for s in a['seeds']]
            self.metrics = json.loads(str(a['test_metrics_json']))
            self.nets, self.cam_layers = [], []
            for s in self.seeds:
                net, cam = build_net(self.arch)
                g = f[f'seed_{s}']
                net.load_state_dict({k: torch.as_tensor(np.asarray(g[k][()])) for k in g.keys()})
                net.to(self.device).eval()
                self.nets.append(net)
                self.cam_layers.append(cam)

    def preprocess(self, img):
        """PIL image / path -> (model input (3,H,W) normalised, grey image (H,W) in [0,1])."""
        if isinstance(img, (str, bytes)) or hasattr(img, '__fspath__'):
            img = Image.open(img)
        a = np.asarray(img.convert('L'))
        c = crop_brain(a, int(self.size * self.cache_scale))
        t = torch.from_numpy(np.array(c)).unsqueeze(0).unsqueeze(0).float() / 255.0
        t = F.interpolate(t, size=(self.size, self.size), mode='bilinear', antialias=True, align_corners=False)[0]
        x = (t.expand(3, -1, -1) - MEAN) / STD
        return x, t[0].numpy()

    @torch.no_grad()
    def predict(self, img):
        x, gray = self.preprocess(img)
        probs = np.stack([torch.softmax(n(x.unsqueeze(0).to(self.device)).float(), 1)[0].cpu().numpy() for n in self.nets])
        p = probs.mean(0)
        label = int(p[1] >= self.threshold)
        conf = float(p[1] if label == 1 else 1 - p[1])
        return dict(modality=self.modality, label=CLASS_NAMES[label], label_id=label, p_stroke=float(p[1]),
                    threshold=self.threshold, confidence=conf, per_seed_p_stroke=[float(q[1]) for q in probs])

    def gradcam(self, img, target=None):
        """Grad-CAM averaged over the seeds. target = class index (default: the predicted class)."""
        res = self.predict(img)
        cls = res['label_id'] if target is None else int(target)
        x, gray = self.preprocess(img)
        cams = []
        for net, layer in zip(self.nets, self.cam_layers):
            store = {}

            def fwd(mod, inp, out):
                store['a'] = out
                out.register_hook(lambda g: store.__setitem__('g', g))

            h = layer.register_forward_hook(fwd)
            net.zero_grad(set_to_none=True)
            logits = net(x.unsqueeze(0).to(self.device))
            logits[0, cls].backward()
            h.remove()
            a, g = store['a'].detach(), store['g'].detach()
            cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(self.size, self.size), mode='bilinear', align_corners=False)[0, 0]
            cam = cam - cam.min()
            cams.append((cam / (cam.max() + 1e-8)).cpu().numpy())
        cam = np.mean(cams, 0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        res.update(cam=cam, gray=gray, cam_class=CLASS_NAMES[cls])
        return res


def overlay(gray, cam, alpha_max=0.6):
    """Heat map blended over the grey image; the image stays visible where the map is weak."""
    import matplotlib
    heat = matplotlib.colormaps['jet'](cam)[..., :3]
    mask = (gray > 0.04).astype(np.float32)
    a = (alpha_max * np.clip(cam, 0, 1) ** 0.9 * mask)[..., None]
    base = np.repeat(gray[..., None], 3, axis=2)
    return np.clip(base * (1 - a) + heat * a, 0, 1)
