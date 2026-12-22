"""Zero-Shot Classification Engine for Vision-Language Models."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from ..utils.metrics import compute_metrics


def build_text_classifier(
    wrapper,
    classes: List[str],
    templates: List[str],
    device: str = "cuda"
) -> torch.Tensor:
    """Builds a zero-shot text classification weight matrix via prompt ensembling.

    For each class, generates K prompts, embeds them, averages the vectors,
    and L2-normalizes the resulting class centroid.

    Args:
        wrapper: DualEncoderWrapper instance.
        classes: List of class name strings.
        templates: List of prompt template strings containing '{label}'.
        device: Device to place the tensor on.

    Returns:
        Weight matrix of shape (num_classes, embed_dim), L2-normalized.
    """
    class_embeddings = []

    for c in classes:
        prompts = [tmpl.format(label=c) for tmpl in templates]
        # Encode all template variations for class c
        prompt_vectors = wrapper.encode_text(prompts, normalize=True)  # (K, D)
        # Average embeddings across templates
        class_vector = prompt_vectors.mean(dim=0)  # (D,)
        # Re-normalize
        class_vector = F.normalize(class_vector, p=2, dim=-1)
        class_embeddings.append(class_vector)

    text_classifier = torch.stack(class_embeddings, dim=0)  # (C, D)
    return text_classifier.to(device)


def evaluate_zero_shot(
    image_embeddings: Union[torch.Tensor, np.ndarray],
    text_classifier: Union[torch.Tensor, np.ndarray],
    y_true: Union[torch.Tensor, np.ndarray],
    logit_scale: Optional[float] = None,
    logit_bias: Optional[float] = None,
    use_sigmoid_probs: bool = True
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluates zero-shot performance between image embeddings and text classifier.

    Args:
        image_embeddings: Tensor or array of shape (N, D), L2-normalized.
        text_classifier: Tensor or array of shape (C, D), L2-normalized.
        y_true: Ground truth integer class labels (N,).
        logit_scale: Optional temperature parameter from SigLIP.
        logit_bias: Optional bias parameter from SigLIP.
        use_sigmoid_probs: Whether to use SigLIP pairwise sigmoid probabilities.

    Returns:
        (metrics_dict, y_pred, y_prob)
    """
    if isinstance(image_embeddings, np.ndarray):
        image_embeddings = torch.from_numpy(image_embeddings)
    if isinstance(text_classifier, np.ndarray):
        text_classifier = torch.from_numpy(text_classifier)
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()

    # Cosine similarities: (N, C)
    sims = torch.matmul(image_embeddings, text_classifier.T)

    if logit_scale is not None:
        logits = sims * torch.exp(torch.tensor(logit_scale))
    else:
        logits = sims * 100.0  # default temperature scaling

    if logit_bias is not None:
        logits = logits + logit_bias

    if use_sigmoid_probs:
        # SigLIP native sigmoid probabilities
        raw_probs = torch.sigmoid(logits)
        probs = raw_probs / raw_probs.sum(dim=-1, keepdim=True)
    else:
        # Standard CLIP softmax
        probs = F.softmax(logits, dim=-1)

    y_pred = torch.argmax(probs, dim=-1).cpu().numpy()
    y_prob = probs.cpu().numpy()

    metrics = compute_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        num_classes=text_classifier.shape[0]
    )

    return metrics, y_pred, y_prob
