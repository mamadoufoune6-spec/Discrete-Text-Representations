import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        beta: float = 0.25
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

        #create and initialising codebook
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.normal_(
    self.codebook.weight,
    mean=0.0,
    std=0.2
)
    def forward(self, z_e: torch.Tensor):

        #flattening input from 3 to 2d
        B, T, D = z_e.shape
        z_flat = z_e.reshape(B * T, D)

        #Calculate distances
        distances = torch.cdist(z_flat, self.codebook.weight)

        #Find nearest codebook indices
        _, indices = torch.min(distances, dim=1)

        # Retrieve codebook embeddings
        z_q = self.codebook(indices)

        #Restore original shape
        z_q = z_q.reshape(B, T, D)
        #straight through estimator for backpropagation
        z_st = z_e + (z_q - z_e).detach()
        #Compute loss for backpropagation using mse and sgd
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        loss = codebook_loss + self.beta * commitment_loss
        return z_st, indices.reshape(B, T), loss
def main():
    vq = VectorQuantizer(
        num_embeddings=3,
        embedding_dim=2,
        beta=0.25
    )

    # Initialise a fixed codebook for testing
    with torch.no_grad():
        vq.codebook.weight.copy_(torch.tensor([
            [0.0, 0.0],
            [2.0, 2.0],
            [5.0, 5.0]
        ]))

    # Simulate encoder output
    z_e = torch.tensor([[
        [0.1, 0.2],
        [1.8, 2.1],
        [4.9, 5.2]
    ]], requires_grad=True)

    z_st, indices, loss = vq(z_e)

    print("Quantised output:", z_st)
    print("Codebook indices:", indices)
    print("VQ loss:", loss.item())

    # Test 1: Straight-through gradient
    z_st.sum().backward()

    print("\nStraight-through gradient test:")
    print("Encoder gradient:", z_e.grad)
    print("Codebook gradient:", vq.codebook.weight.grad)

    # Reset gradients
    vq.zero_grad()
    z_e.grad = None

    # Test 2: VQ loss gradient
    z_st, indices, loss = vq(z_e)
    loss.backward()

    print("\nVQ loss gradient test:")
    print("Encoder gradient:", z_e.grad)
    print("Codebook gradient:", vq.codebook.weight.grad)


if __name__ == "__main__":
    main()