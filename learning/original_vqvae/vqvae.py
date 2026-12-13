import torch
import torch.nn as nn
import torch.nn.functional as F

from quantiser import VectorQuantizer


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

        #Initialising the layers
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
        #Implement the forward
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

        #Initialise the decoder network
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, z_q: torch.Tensor):
        return self.network(z_q)


class VQVAE(nn.Module):

    def __init__(
        self,
        vocab_size: int = 32000,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_embeddings: int = 512,
        beta: float = 0.25
    ):
        super().__init__()

        # Initialise encoder
        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        # Initialise quantizer
        self.quantizer = VectorQuantizer(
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
        # Quantise
        z_q, indices, vq_loss = self.quantizer(z_e)
        # Decode
        logits = self.decoder(z_q)
        # Calculate total loss
        reconstruction_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            x.reshape(-1),
            reduction='mean'
        )   
        total_loss = vq_loss + reconstruction_loss
        return logits,indices, total_loss

def main():
    torch.manual_seed(42)

    model = VQVAE()
    optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4
)
    # Fixed training batch
    x = torch.randint(0, 32000, (2, 8))

    model.train()

    for step in range(501):

        optimizer.zero_grad()

        logits, indices, loss = model(x)

        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            with torch.no_grad():
                z_e = model.encoder(x)
                print(
                        "Encoder RMS:", z_e.square().mean().sqrt().item(),
                        "Codebook RMS:",
                        model.quantizer.codebook.weight.square().mean().sqrt().item())
                predictions = logits.argmax(dim=-1)
                accuracy = (
                    predictions == x
                ).float().mean().item()

                active_codes = indices.unique().numel()

                print(
                    f"Step: {step:3d} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Accuracy: {accuracy:.2%} | "
                    f"Active codes: {active_codes}"
                )


if __name__ == "__main__":
    main()
