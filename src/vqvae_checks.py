"""Small mathematical checks of the existing learning implementations."""
import torch
from quantiser import VectorQuantizer
from residual_quantiser import ResidualVectorQuantizer
from vqvae import VQVAE
from rvqvae import RVQVAE


def verify_math():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        vq = VectorQuantizer(3, 2, .25)
        with torch.no_grad():
            vq.codebook.weight.copy_(torch.tensor([[0., 0.], [2., 2.], [5., 5.]]))
        z = torch.tensor([[[.1, .2], [1.8, 2.1], [4.9, 5.2]]], requires_grad=True)
        q, indices, loss = vq(z)
        assert indices.tolist() == [[0, 1, 2]]
        assert torch.allclose(q, vq.codebook(indices))
        q.sum().backward()
        assert torch.equal(z.grad, torch.ones_like(z))
        assert vq.codebook.weight.grad is None
        z.grad = None
        loss.backward()
        expected = 2 * .25 * (z.detach() - vq.codebook(indices).detach()) / z.numel()
        assert torch.allclose(z.grad, expected, atol=1e-7)
        assert vq.codebook.weight.grad.norm() > 0

        config = dict(vocab_size=17, embedding_dim=4, hidden_dim=8, num_embeddings=5, beta=.25)
        a, b = VQVAE(**config), RVQVAE(**config, num_quantizers=1)
        b.encoder.load_state_dict(a.encoder.state_dict())
        b.decoder.load_state_dict(a.decoder.state_dict())
        b.quantizer.quantizers[0].load_state_dict(a.quantizer.state_dict())
        x = torch.tensor([[0, 3, 5], [1, 3, 8]])
        out_a, out_b = a(x), b(x)
        assert torch.allclose(out_a[0], out_b[0], atol=1e-6)
        assert torch.equal(out_a[1], out_b[1].squeeze(-1))
        assert torch.allclose(out_a[2], out_b[2], atol=1e-6)
        out_a[2].backward()
        out_b[2].backward()
        for pa, pb in zip(a.encoder.parameters(), b.encoder.parameters()):
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6)
        for pa, pb in zip(a.decoder.parameters(), b.decoder.parameters()):
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6)
        assert torch.allclose(a.quantizer.codebook.weight.grad,
                              b.quantizer.quantizers[0].codebook.weight.grad, atol=1e-6)
        assert a.encoder.network[-1].elementwise_affine is False
        assert b.encoder.network[-1].elementwise_affine is False

        rvq = ResidualVectorQuantizer(3, 5, 4, .25)
        z = torch.randn(2, 3, 4, requires_grad=True)
        stage_losses, residuals, codes = [], [], []
        def capture(module, inputs, output):
            residuals.append(inputs[0].detach())
            codes.append(module.codebook(output[1]).detach())
            stage_losses.append(output[2])
        handles = [stage.register_forward_hook(capture) for stage in rvq.quantizers]
        q, _, total = rvq(z)
        q.sum().backward(retain_graph=True)
        assert torch.equal(z.grad, torch.ones_like(z))
        assert all(stage.codebook.weight.grad is None for stage in rvq.quantizers)
        expected = sum(2 * .25 * (r - c) / z.numel() for r, c in zip(residuals, codes))
        actual = torch.autograd.grad(total, z, retain_graph=True)[0]
        assert torch.allclose(actual, expected, atol=1e-6)
        for stage, own_loss in zip(rvq.quantizers, stage_losses):
            full_grad = torch.autograd.grad(total, stage.codebook.weight, retain_graph=True)[0]
            own_grad = torch.autograd.grad(own_loss, stage.codebook.weight, retain_graph=True)[0]
            assert torch.allclose(full_grad, own_grad, atol=1e-6)
        for handle in handles:
            handle.remove()
    return {"nearest_neighbour": True, "vq_ste_identity": True,
            "stopped_gradient_losses": True, "one_stage_forward_and_gradient_equivalence": True,
            "rvq_single_global_ste": True, "detached_residual_gradient_routing": True,
            "encoder_non_affine_layernorm": True}
