from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vqvae_checks import verify_math
from rvqvae import RVQVAE

class QuantizationChecks(unittest.TestCase):
    def test_analytical_checks(self):
        torch.set_num_threads(2)
        checks = verify_math()
        self.assertTrue(checks)
        self.assertTrue(all(checks.values()))

    def test_code_only_decoding_and_optimizer_step(self):
        torch.manual_seed(42)
        for stages in (1, 2, 3):
            model = RVQVAE(vocab_size=17, embedding_dim=4, hidden_dim=8,
                           num_embeddings=5, num_quantizers=stages)
            x = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
            logits, codes, loss = model(x)
            self.assertEqual(tuple(codes.shape), (2, 4, stages))
            lookup = sum(q.codebook(codes[..., i]) for i, q in enumerate(model.quantizer.quantizers))
            self.assertTrue(torch.allclose(model.decoder(lookup), logits, atol=1e-6))
            before = model.encoder.embedding.weight.detach().clone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            optimizer.step()
            self.assertFalse(torch.equal(before, model.encoder.embedding.weight))

if __name__ == '__main__':
    unittest.main()
