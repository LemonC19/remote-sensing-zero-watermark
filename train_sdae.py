"""Three sigmoid denoising autoencoders, pretraining followed by fine tuning."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from torch import nn

from watermark import SIDE, load_image, principal_component


class Encoder(nn.Module):
    def __init__(self, side, widths):
        super().__init__()
        self.side = side
        self.widths = tuple(widths)
        self.layers = nn.ModuleList([
            nn.Linear(a, b) for a, b in zip((side ** 2, *widths[:-1]), widths)
        ])

    def forward(self, flat):
        for layer in self.layers:
            flat = layer(flat).sigmoid()
        return flat

    @torch.inference_mode()
    def bits(self, patches):
        flat = torch.from_numpy(patches.reshape(len(patches), -1)).float().div_(255)
        features = self(flat).numpy()
        return (features < features.mean(axis=1, keepdims=True)).reshape(-1, SIDE, SIDE)


def load_encoder(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Encoder(checkpoint["side"], checkpoint["widths"])
    model.load_state_dict(checkpoint["encoder"])
    return model.eval()


def corrupt(patch, method, rng):
    height, width = patch.shape
    if method == "blur":
        return cv2.GaussianBlur(patch, (0, 0), 0.8)
    if method == "noise":
        return (patch + rng.normal(0, 4, patch.shape)).clip(0, 255).astype(np.uint8)
    if method == "jpeg":
        _, compressed = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, 55])
        return cv2.imdecode(compressed, cv2.IMREAD_GRAYSCALE)
    if method == "scale":
        reduced = cv2.resize(patch, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
        return cv2.resize(reduced, (width, height), interpolation=cv2.INTER_LINEAR)
    center = ((width - 1) / 2, (height - 1) / 2)
    if method == "rotate":
        affine = cv2.getRotationMatrix2D(center, float(rng.uniform(-4, 4)), 1)
    else:
        shear = float(rng.uniform(-0.08, 0.08))
        affine = np.float32([[1, shear, -shear * center[1]], [0, 1, 0]])
    return cv2.warpAffine(patch, affine, (width, height), borderMode=cv2.BORDER_REFLECT_101)


def training_pairs(paths, side, patches_per_image, rng):
    clean, damaged = [], []
    methods = ["blur", "noise", "jpeg", "scale", "rotate", "shear"]
    for path in paths:
        gray, _ = principal_component(load_image(path))
        height, width = gray.shape
        # Sample at the same range of patch footprints as the normalized LSFRs.
        min_length, max_length = max(24, side // 2), min(height, width, side * 2)
        if min_length > max_length:
            raise ValueError(f"Training image is too small for a {side}-pixel patch: {path}")
        for index in range(patches_per_image):
            length = int(rng.integers(min_length, max_length + 1))
            y = rng.integers(0, height - length + 1)
            x = rng.integers(0, width - length + 1)
            patch = cv2.resize(gray[y:y + length, x:x + length], (side, side),
                               interpolation=cv2.INTER_AREA)
            clean.append(patch)
            damaged.append(corrupt(patch, methods[index % len(methods)], rng))
    return tuple(torch.tensor(np.asarray(items).reshape(len(items), -1)).float().div_(255)
                 for items in (clean, damaged))


def optimize(parameters, predict, clean, damaged, steps, l2, batch_size):
    parameters = list(parameters)
    weights = [param for param in parameters if param.ndim == 2]
    optimizer = torch.optim.LBFGS(parameters, lr=1, max_iter=steps, history_size=1,
                                  tolerance_change=1e-10)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for target, inputs in zip(clean.split(batch_size), damaged.split(batch_size)):
            loss = 0.5 * (predict(inputs) - target).square().sum() / len(clean)
            loss.backward()
            value += loss.detach()
        regularizer = 0.5 * l2 * sum(weight.square().sum() for weight in weights)
        regularizer.backward()
        return value + regularizer.detach()
    optimizer.step(closure)


def train(train_paths, validation_paths, output, side, widths, steps, patch_count,
          seed, l2, batch_size, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    clean, damaged = training_pairs(train_paths, side, patch_count, rng)
    validation, validation_damaged = training_pairs(validation_paths, side, patch_count, rng)
    clean, damaged = clean.to(device), damaged.to(device)
    validation, validation_damaged = validation.to(device), validation_damaged.to(device)
    encoder = Encoder(side, widths).to(device)
    decoders = nn.ModuleList()
    layer_clean, layer_damaged = clean, damaged
    for number, layer in enumerate(encoder.layers, 1):
        decoder = nn.Linear(layer.out_features, layer.in_features, device=device)
        decoders.append(decoder)
        def reconstruct(inputs):
            return decoder(layer(inputs).sigmoid()).sigmoid()
        optimize([*layer.parameters(), *decoder.parameters()], reconstruct,
                 layer_clean, layer_damaged, steps, l2, batch_size)
        with torch.no_grad():
            layer_clean = layer(layer_clean).sigmoid()
            layer_damaged = layer(layer_damaged).sigmoid()
        print(f"Pretrained DAE {number}/{len(widths)}.", flush=True)

    def reconstruct_full(inputs):
        features = encoder(inputs)
        for layer in reversed(decoders):
            features = layer(features).sigmoid()
        return features

    def validation_error():
        with torch.no_grad():
            return float((reconstruct_full(validation_damaged) - validation).square().mean())

    before = validation_error()
    # Save the pretrained encoder while selecting between it and fine-tuning.
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    metadata = dict(side=side, widths=list(widths), seed=seed, l2=l2, steps=steps, device=device,
                    patch_count=patch_count, batch_size=batch_size,
                    train=[p.name for p in train_paths], validation=[p.name for p in validation_paths])
    try:
        torch.save(dict(metadata, encoder=encoder.state_dict()), temporary)
        optimize([*encoder.parameters(), *decoders.parameters()], reconstruct_full, clean,
                 damaged, steps, l2, batch_size)
        after = validation_error()
        selected = "fine_tuned" if after <= before else "pretrained"
        if selected == "pretrained":
            encoder = load_encoder(temporary)
        metadata.update(validation_mse_before=before, validation_mse_after=after,
                        selected=selected)
        torch.save(dict(metadata, encoder=encoder.state_dict()), temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata
