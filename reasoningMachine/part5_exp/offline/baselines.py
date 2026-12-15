"""
                        .

Uniform baseline:    (a) = 0.25, NLL = log(4)     1.386
Marginal baseline:   (a) =                            
"""

import numpy as np
import torch
from torch.utils.data import DataLoader


def _flatten_labels(batch_data):
    """       SequenceDataset     2D label: (batch, seq_len)     (N,) 1D."""
    labels = batch_data["label"].numpy()
    if labels.ndim == 2:
        #     mask                   ,                   
        if "mask" in batch_data:
            mask = batch_data["mask"].numpy().astype(bool)
            return labels[mask]
        else:
            return labels.reshape(-1)
    return labels


def compute_uniform_baseline(dataloader: DataLoader) -> dict:
    """
    Uniform baseline:                            (a)=0.25.

    NLL = -mean(log(0.25)) = log(4)     1.386
    Accuracy = 0.25
    """
    A = 4
    total_nll, total_acc, n = 0.0, 0.0, 0

    for batch_data in dataloader:
        labels = _flatten_labels(batch_data)
        n_frames = len(labels)
        nll = -np.log(1.0 / A) * n_frames
        acc = n_frames / A  #          :                       = 1/A
        total_nll += nll
        total_acc += acc
        n += n_frames

    return {
        "name": "uniform",
        "nll": total_nll / max(n, 1),
        "accuracy": total_acc / max(n, 1),
        "description": "  (a)=0.25 for all a",
    }


def compute_marginal_baseline(dataloader: DataLoader) -> dict:
    """
    Marginal baseline:                                                    .

      (a) = count(a) / N  (               )
    NLL = -mean(log   (y_t))
    """
    #          :                            
    action_counts = np.zeros(4)
    total_frames = 0
    batches = []
    for batch_data in dataloader:
        labels = _flatten_labels(batch_data)
        for a in range(4):
            action_counts[a] += (labels == a).sum()
        total_frames += len(labels)
        batches.append((labels,))

    marginal_probs = action_counts / max(total_frames, 1)

    #          :                 labels           NLL/acc
    total_nll, total_acc, n = 0.0, 0.0, 0
    for (labels,) in batches:
        log_probs = np.log(marginal_probs[labels] + 1e-8)
        total_nll += -log_probs.sum()
        best_action = marginal_probs.argmax()
        total_acc += (labels == best_action).sum()
        n += len(labels)

    return {
        "name": "marginal",
        "nll": total_nll / max(n, 1),
        "accuracy": total_acc / max(n, 1),
        "marginal_probs": marginal_probs.tolist(),
        "best_action": int(marginal_probs.argmax()),
        "description": f"  (a) = {marginal_probs.round(3).tolist()}",
    }
