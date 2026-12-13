"""Forward hooks and token-weighted diagnostics; the model objective is unchanged."""
from collections import Counter
import math

import torch
import torch.nn.functional as F


class Capture:
    def __init__(self, model):
        self.stages = model.quantizer.quantizers
        self.handles = [model.encoder.register_forward_hook(self.encoder),
                        model.quantizer.register_forward_hook(self.quantized)]
        for i, stage in enumerate(self.stages):
            self.handles.append(stage.register_forward_hook(self.stage_hook(i)))
        self.stage_values = {}

    def encoder(self, module, inputs, output):
        self.z_e = output.detach()

    def quantized(self, module, inputs, output):
        self.z_q = output[0].detach()

    def stage_hook(self, i):
        def hook(module, inputs, output):
            self.stage_values[i] = (inputs[0].detach(), output[0].detach(), output[1].detach(), output[2].detach())
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def gradient_norm(module):
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    value = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])).item() if gradients else 0.0
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite gradient norm.")
    return value


@torch.no_grad()
def observe(capture, x, logits, indices, loss, train_counts):
    token_ce = F.cross_entropy(logits.detach().reshape(-1, logits.size(-1)), x.reshape(-1), reduction="none")
    if not torch.isfinite(loss) or not torch.isfinite(token_ce).all():
        raise FloatingPointError("Non-finite reconstruction objective.")
    predicted = logits.detach().argmax(-1)
    correct = predicted.eq(x)
    seen = train_counts[x.reshape(-1)] > 0
    result = {"tokens": x.numel(), "sequences": x.shape[0], "loss": loss.item(),
              "reconstruction_ce": token_ce.mean().item(), "accuracy": correct.float().mean().item(),
              "exact_sequence_accuracy": correct.all(-1).float().mean().item(),
              "encoder_mean_square": capture.z_e.square().mean().item(),
              "quantized_mean_square": capture.z_q.square().mean().item()}
    for name, mask in (("seen", seen), ("unseen", ~seen)):
        result[name] = {"tokens": mask.sum().item(),
                        "correct": correct.reshape(-1)[mask].sum().item(),
                        "ce_sum": token_ce[mask].sum().item()}
    stages = []
    for i, module in enumerate(capture.stages):
        residual, q_st, idx, stage_loss = capture.stage_values[i]
        q = module.codebook(idx).detach()
        mse = F.mse_loss(q, residual).item()
        stages.append({"codebook_loss": mse, "commitment_loss": mse,
                       "weighted_commitment_loss": module.beta * mse,
                       "quantization_loss": stage_loss.item(),
                       "residual_before_mse": residual.square().mean().item(),
                       "residual_after_mse": (residual - q_st).square().mean().item(),
                       "codebook_mean_square": module.codebook.weight.square().mean().item(),
                       "selected_mean_square": q.square().mean().item()})
    result["stages"] = stages
    result["quantization_loss"] = sum(s["quantization_loss"] for s in stages)
    if not math.isclose(result["loss"], result["reconstruction_ce"] + result["quantization_loss"], rel_tol=1e-5, abs_tol=1e-5):
        raise AssertionError("Reconstructed diagnostics disagree with the original model objective.")
    result["indices"] = indices.detach().reshape(-1, len(stages)).cpu()
    for key in ("encoder_mean_square", "quantized_mean_square"):
        if not math.isfinite(result[key]):
            raise FloatingPointError("Non-finite latent diagnostic.")
    return result


def entropy(counts):
    total = sum(counts)
    return -sum((c / total) * math.log2(c / total) for c in counts if c) if total else 0.0


class Metrics:
    def __init__(self, stages, codebook_size, track_tuples=True):
        self.tokens = self.sequences = 0
        self.sums = Counter()
        self.stage_sums = [Counter() for _ in range(stages)]
        self.assignments = [torch.zeros(codebook_size, dtype=torch.long) for _ in range(stages)]
        self.tuples = Counter()
        self.track_tuples = track_tuples
        self.groups = {k: Counter() for k in ("seen", "unseen")}
        self.gradient_sums = Counter()
        self.gradient_batches = 0

    def add(self, observation):
        n, b = observation["tokens"], observation["sequences"]
        self.tokens += n
        self.sequences += b
        for key in ("loss", "reconstruction_ce", "quantization_loss", "accuracy", "encoder_mean_square", "quantized_mean_square"):
            self.sums[key] += observation[key] * n
        self.sums["exact_sequence_accuracy"] += observation["exact_sequence_accuracy"] * b
        for i, stage in enumerate(observation["stages"]):
            for key, value in stage.items():
                self.stage_sums[i][key] += value * n
            self.assignments[i] += torch.bincount(observation["indices"][:, i], minlength=len(self.assignments[i]))
        if self.track_tuples:
            self.tuples.update(map(tuple, observation["indices"].tolist()))
        for name in self.groups:
            self.groups[name].update(observation[name])

    def gradients(self, encoder, decoder, codebooks):
        self.gradient_batches += 1
        self.gradient_sums["encoder"] += encoder
        self.gradient_sums["decoder"] += decoder
        for i, norm in enumerate(codebooks):
            self.gradient_sums[f"codebook_{i}"] += norm

    def summary(self):
        result = {key: value / self.tokens for key, value in self.sums.items() if key != "exact_sequence_accuracy"}
        result["exact_sequence_accuracy"] = self.sums["exact_sequence_accuracy"] / self.sequences
        result["tokens"], result["sequences"] = self.tokens, self.sequences
        result["reconstruction_perplexity"] = math.exp(result["reconstruction_ce"])
        result["encoder_rms"] = math.sqrt(result.pop("encoder_mean_square"))
        result["quantized_rms"] = math.sqrt(result.pop("quantized_mean_square"))
        result["stages"] = []
        for totals, counts in zip(self.stage_sums, self.assignments):
            stage = {key: value / self.tokens for key, value in totals.items()}
            stage["codebook_rms"] = math.sqrt(stage.pop("codebook_mean_square"))
            stage["selected_code_rms"] = math.sqrt(stage.pop("selected_mean_square"))
            stage["active_codes"] = counts.count_nonzero().item()
            stage["unused_percentage"] = 100 * (1 - stage["active_codes"] / len(counts))
            stage["entropy_bits"] = entropy(counts.tolist())
            stage["assignment_perplexity"] = 2 ** stage["entropy_bits"]
            stage["assignment_counts"] = counts.tolist()
            result["stages"].append(stage)
        result["unique_code_tuples"] = len(self.tuples) if self.track_tuples else None
        result["joint_entropy_bits"] = entropy(self.tuples.values()) if self.track_tuples else None
        result["marginal_entropy_sum_bits"] = sum(s["entropy_bits"] for s in result["stages"])
        for name, totals in self.groups.items():
            n = totals["tokens"]
            ce = totals["ce_sum"] / n if n else None
            result[name] = {"tokens": n, "fraction": n / self.tokens,
                            "accuracy": totals["correct"] / n if n else None,
                            "reconstruction_ce": ce,
                            "reconstruction_perplexity": math.exp(ce) if ce is not None else None}
        result["gradient_norms"] = {key: value / self.gradient_batches for key, value in self.gradient_sums.items()} if self.gradient_batches else None
        return result
