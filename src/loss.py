import torch
import torch.nn.functional as F


def reconstruction_loss(recon_logits, x):
    pixel_loss = F.binary_cross_entropy_with_logits(
        recon_logits, x, reduction="none"
    )

    image_loss = pixel_loss.flatten(start_dim=1).sum(dim=1)

    return image_loss.mean()