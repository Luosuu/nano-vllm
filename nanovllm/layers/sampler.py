import torch
from torch import nn

from nanovllm.profiler import proton_scope


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def _forward_impl(self, logits: torch.Tensor, temperatures: torch.Tensor):
        """Core sampling logic (compiled with torch.compile)."""
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        """Sample tokens from logits, annotated with proton_scope."""
        with proton_scope("Sampler.forward"):
            return self._forward_impl(logits, temperatures)
