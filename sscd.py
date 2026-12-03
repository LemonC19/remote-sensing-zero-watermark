"""Optional frozen copy-detection model adapter."""
import cv2
import numpy as np
from PIL import Image
import torch


class SSCD:
    def __init__(self, model, device, batch_size):
        self.model = torch.jit.load(str(model), map_location=device).eval()
        self.device = device
        self.batch_size = batch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, images):
        inputs = []
        for image in images:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            inputs.append(np.asarray(Image.fromarray(rgb).resize((320, 320), Image.Resampling.BILINEAR)))
        result = []
        for offset in range(0, len(inputs), self.batch_size):
            batch = torch.as_tensor(np.stack(inputs[offset:offset + self.batch_size]), device=self.device)
            batch = batch.permute(0, 3, 1, 2).float().div_(255)
            embedding = self.model((batch - self.mean) / self.std).float()
            result.append(torch.nn.functional.normalize(embedding, dim=1).cpu().numpy())
        return np.concatenate(result)
