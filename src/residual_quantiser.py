import torch
import torch.nn as nn

from quantiser import VectorQuantizer


class ResidualVectorQuantizer(nn.Module):

    def __init__(
        self,
        num_quantizers: int = 3,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25
    ):
        super().__init__()

        if num_quantizers < 1:
            raise ValueError("At least one quantizer is required")

        self.num_quantizers = num_quantizers

        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                beta=beta
            )
            for _ in range(num_quantizers)
        ])

    def forward(self, z_e: torch.Tensor):

        residual = z_e
        quantized = torch.zeros_like(z_e)
        total_loss = 0.0
        all_indices = []

        for quantizer in self.quantizers:

            q, indices, vq_loss = quantizer(residual)

            quantized = quantized + q.detach()
            residual = residual - q.detach()

            total_loss = total_loss + vq_loss
            all_indices.append(indices)

        z_st = z_e + (quantized - z_e).detach()
        indices = torch.stack(all_indices, dim=-1)

        return z_st, indices, total_loss