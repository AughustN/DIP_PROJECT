"""Model Loader and Feature Extractor Wrapper for MedSigLIP and SigLIP-400M."""

from typing import Dict, Tuple, Union
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor


class DualEncoderWrapper:
    """Unified wrapper around SigLIP and MedSigLIP vision-language models."""

    def __init__(self, model_id: str, device: str = "cuda", precision: str = "bfloat16"):
        self.model_id = model_id
        self.device = device
        self.dtype = torch.bfloat16 if precision == "bfloat16" and torch.cuda.is_bf16_supported() else (
            torch.float16 if precision in ("float16", "bfloat16") else torch.float32
        )

        print(f"[*] Loading model from {model_id} on {device} ({self.dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True
        ).to(self.device)
        self.model.eval()

        # Retrieve logit scale and bias if present
        self.logit_scale = getattr(self.model, "logit_scale", None)
        self.logit_bias = getattr(self.model, "logit_bias", None)

    @torch.inference_mode()
    def encode_images(self, images, normalize: bool = True) -> torch.Tensor:
        """Encodes PIL Images or tensor batches into L2-normalized visual embeddings."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)

        # Vision model forward
        if hasattr(self.model, "get_image_features"):
            features = self.model.get_image_features(**inputs)
        elif hasattr(self.model, "vision_model"):
            vision_out = self.model.vision_model(**inputs)
            features = vision_out.pooler_output if hasattr(vision_out, "pooler_output") else vision_out[0][:, 0]
        else:
            raise NotImplementedError(f"Model architecture not recognized for image encoding: {self.model_id}")

        if normalize:
            features = F.normalize(features, p=2, dim=-1)
        return features

    @torch.inference_mode()
    def encode_text(self, text_list, normalize: bool = True) -> torch.Tensor:
        """Encodes list of strings into L2-normalized text embeddings."""
        inputs = self.processor(text=text_list, padding="max_length", truncation=True, return_tensors="pt").to(self.device)

        if hasattr(self.model, "get_text_features"):
            features = self.model.get_text_features(**inputs)
        elif hasattr(self.model, "text_model"):
            text_out = self.model.text_model(**inputs)
            features = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out[0][:, 0]
        else:
            raise NotImplementedError(f"Model architecture not recognized for text encoding: {self.model_id}")

        if normalize:
            features = F.normalize(features, p=2, dim=-1)
        return features
