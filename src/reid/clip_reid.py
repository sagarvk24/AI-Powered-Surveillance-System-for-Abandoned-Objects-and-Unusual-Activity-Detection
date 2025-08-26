import cv2
import torch
import open_clip
import numpy as np
from PIL import Image
from typing import List


class CLIPReID:
    def __init__(
        self, device: str, model_name: str = "ViT-B-32", ckpt: str = "laion2b_s34b_b79k"
    ):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=ckpt
        )
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def extract(
        self, frame_bgr: np.ndarray, boxes_xyxy: List[List[float]]
    ) -> np.ndarray:
        if not boxes_xyxy:
            return np.empty((0, 512), dtype=np.float32)

        imgs = []
        H, W = frame_bgr.shape[:2]
        for b in boxes_xyxy:
            x1, y1, x2, y2 = [int(v) for v in b]
            x1 = max(0, min(W - 1, x1))
            y1 = max(0, min(H - 1, y1))
            x2 = max(0, min(W - 1, x2))
            y2 = max(0, min(H - 1, y2))
            if x2 <= x1 or y2 <= y1:
                pil = Image.new("RGB", (224, 224), (0, 0, 0))
            else:
                crop = frame_bgr[y1:y2, x1:x2]
                pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            imgs.append(self.preprocess(pil))

        batch = torch.stack(imgs, dim=0).to(self.device)
        feats = self.model.encode_image(batch)
        feats = torch.nn.functional.normalize(feats, dim=1)
        return feats.detach().cpu().numpy().astype(np.float32)
