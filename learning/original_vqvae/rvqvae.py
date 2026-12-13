import torch
import torch.nn as nn
import torch.nn.functional as F

from residual_quantisaer import ResidualVectorQuantizer


class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        # Initialise encoder network
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(
                embedding_dim,
                elementwise_affine=False
            )
        )

    def forward(self, x: torch.Tensor):

        embedded = self.embedding(x)
        encoded = self.network(embedded)

        return encoded


class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512
    ):
        super().__init__()

        # Initialise decoder network
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, z_q: torch.Tensor):

        return self.network(z_q)


class RVQVAE(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        num_quantizers: int = 3,
        beta: float = 0.25
    ):
        super().__init__()

        # Initialise encoder
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        # Initialise residual quantizer
        self.quantizer = ResidualVectorQuantizer(
            num_quantizers=num_quantizers,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            beta=beta
        )

        # Initialise decoder
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

    def forward(self, x: torch.Tensor):

        # Encode
        z_e = self.encoder(x)

        # Residual quantisation
        z_q, indices, vq_loss = self.quantizer(z_e)

        # Decode
        logits = self.decoder(z_q)

        # Reconstruction loss
        reconstruction_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            x.reshape(-1)
        )

        # Total loss
        total_loss = reconstruction_loss + vq_loss

        return logits, indices, total_loss


def main():

    torch.manual_seed(42)

    # Fixed training batch
    generator = torch.Generator().manual_seed(42)

    x = torch.randint(
        0, 32000, (2, 8),
        generator=generator
    )

    # Initialise model
    model = RVQVAE(
        num_quantizers=3
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    model.train()

    for step in range(501):

        optimizer.zero_grad()

        # Forward pass
        logits, indices, loss = model(x)

        # Backward pass
        loss.backward()

        if step % 20 == 0:

            with torch.no_grad():

                # Reconstruction accuracy
                predictions = logits.argmax(dim=-1)

                accuracy = (
                    predictions == x
                ).float().mean().item()

                # Separate losses
                rec_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    x.reshape(-1)
                )

                vq_loss = loss - rec_loss

                # Encoder RMS
                z_e = model.encoder(x)

                encoder_rms = (
                    z_e.square().mean().sqrt().item()
                )

                # Active codes per codebook
                active_codes = [
                    indices[..., i].unique().numel()
                    for i in range(
                        model.quantizer.num_quantizers
                    )
                ]

                # RMS of each codebook
                codebook_rms = [
                    q.codebook.weight.square()
                    .mean().sqrt().item()
                    for q in model.quantizer.quantizers
                ]

                codebook_rms = [
                    round(value, 4)
                    for value in codebook_rms
                ]

                print(
                    f"Step: {step:3d} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Rec: {rec_loss.item():.4f} | "
                    f"VQ: {vq_loss.item():.4f} | "
                    f"Acc: {accuracy:.2%} | "
                    f"Codes: {active_codes} | "
                    f"Encoder RMS: {encoder_rms:.4f} | "
                    f"Codebook RMS: {codebook_rms}"
                )

        # Update parameters
        optimizer.step()


if __name__ == "__main__":
    main()