"""Spectral features and an optional frozen Universal Brain iEEG encoder."""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import helmert

from .signals import CHANNELS

EDGES = (4, 8, 13, 20, 35, 55, 90, 140, 200)


def spectral(x):
    """Return log band power (64) and symmetric log covariance coordinates (224)."""
    x = x.astype(float)
    x -= x.mean(axis=-1, keepdims=True)
    taper = np.hanning(500)
    z = np.fft.rfft(x * taper, axis=-1) / np.linalg.norm(taper)
    projection = helmert(8)  # seven independent contrasts after average referencing
    i, j = np.triu_indices(7)
    cov, power = [], []
    for low, high in zip(EDGES, EDGES[1:]):
        band = z[:, :, low:high]  # 1 Hz per bin
        p = (np.abs(band)**2).mean(axis=-1)
        if (p <= 0).any():
            raise ValueError("Channel without spectral power")
        power.append(np.log(p))
        v = projection @ band
        c = (v @ v.conj().swapaxes(-1, -2)).real / band.shape[-1]
        avg = c.trace(axis1=1, axis2=2)[:, None, None] / 7
        values, vectors = np.linalg.eigh(.95*c + .05*avg*np.eye(7))
        if (values <= 0).any():
            raise ValueError("Degenerate covariance")
        mat = (vectors*np.log(values)[:, None, :]) @ vectors.swapaxes(-1, -2)
        cov.append(mat[:, i, j] * np.where(i == j, 1, np.sqrt(2)))
    return {"cov": np.hstack(cov).astype("float32"),
            "power": np.stack(power, axis=2).reshape(len(x), -1).astype("float32")}


class Encoder:
    """Only load the dependencies and local checkpoint on explicit request."""

    def __init__(self, checkpoint, device):
        import torch
        from neuraltrain.models._titan import Attention
        from universal_brain import load_encoder, load_processor

        if not (checkpoint / "config.json").is_file():
            raise ValueError("Supply a local checkpoint directory containing config.json")
        self.device = device
        self.positions = load_processor(checkpoint, device="ieeg").positions
        self.model = load_encoder(checkpoint, device="ieeg", progress=False)
        self.model.eval().requires_grad_(False).float().to(device)
        for layer in self.model.modules():
            if isinstance(layer, Attention):
                layer.varlen = False
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False

    def locations(self, xyz_mm):
        import mne
        from neuralfetch.utils.fnirs_placement import mni152_to_mni305
        from neuralset.extractors.channels import fsaverage_head_to_mni

        if self.positions.coord_frame != "head" or self.positions.normalize is not None:
            raise ValueError("Unexpected iEEG coordinate convention")
        ras = mni152_to_mni305(xyz_mm / 1000)
        head = mne.transforms.apply_trans(np.linalg.inv(fsaverage_head_to_mni()), ras)
        layout = SimpleNamespace(ch_names=CHANNELS, ch_types=["ecog"] * len(CHANNELS))
        return self.positions._compute_positions(layout, ch_locs=head).to(self.device)

    def extract(self, x, xyz_mm, flatten):
        import torch

        position = self.locations(xyz_mm)
        means, flat = [], []
        with torch.inference_mode():
            for batch in torch.from_numpy(x).split(96):
                y = self.model(x=batch.to(self.device),
                               channel_positions=position.expand(len(batch), -1, -1))
                if y.ndim != 3 or y.shape[1] != 16 or not torch.isfinite(y).all():
                    raise ValueError("Expected 16 finite tokens per window")
                means.append(y.mean(1).cpu().numpy())
                if flatten:
                    flat.append(y.flatten(1).cpu().numpy())
        out = {"brain": np.concatenate(means)}
        if flatten:
            out["flatten"] = np.concatenate(flat)
        return out


def extract(x, encoder=None, xyz_mm=None, flatten=False):
    batches = [spectral(x[i:i+256]) for i in range(0, len(x), 256)]
    out = {name: np.concatenate([b[name] for b in batches]) for name in batches[0]}
    if encoder is not None:
        out.update(encoder.extract(x, xyz_mm, flatten))
    return out
