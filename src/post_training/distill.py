"""Knowledge distillation: train a small student to match a bigger teacher's predictions."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor

DistillLoss = Literal["forward_kl", "reverse_kl", "jsd"]


def _kl(
    log_p: Float[Tensor, "*batch vocab"], log_q: Float[Tensor, "*batch vocab"]
) -> Float[Tensor, "*batch"]:
    """``KL(p || q)`` per position, from log-probabilities."""
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def token_divergence(
    student_logits: Float[Tensor, "*batch vocab"],
    teacher_logits: Float[Tensor, "*batch vocab"],
    kind: DistillLoss = "forward_kl",
    temperature: float = 1.0,
    beta: float = 0.5,
) -> Float[Tensor, "*batch"]:
    """Divergence between the teacher's and the student's next-token distributions."""
    if student_logits.size(-1) != teacher_logits.size(-1):
        raise ValueError(
            f"student vocab ({student_logits.size(-1)}) != teacher vocab "
            f"({teacher_logits.size(-1)}); distillation needs the same tokenizer"
        )
    log_s = F.log_softmax(student_logits.float() / temperature, dim=-1)
    log_t = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    if kind == "forward_kl":
        div = _kl(log_t, log_s)
    elif kind == "reverse_kl":
        div = _kl(log_s, log_t)
    elif kind == "jsd":
        if beta <= 0.0:
            div = _kl(log_t, log_s)
        elif beta >= 1.0:
            div = _kl(log_s, log_t)
        else:
            # log of the mixture beta * teacher + (1 - beta) * student, computed stably
            log_m = torch.logsumexp(
                torch.stack([log_t + math.log(beta), log_s + math.log(1.0 - beta)]),
                dim=0,
            )
            div = beta * _kl(log_t, log_m) + (1.0 - beta) * _kl(log_s, log_m)
    else:
        raise ValueError(f"unknown distillation loss {kind!r}")
    return div * temperature**2  # keep gradient size independent of the temperature


def distillation_loss(
    student_logits: Float[Tensor, "batch seq vocab"],
    teacher_logits: Float[Tensor, "batch seq vocab"],
    targets: Int[Tensor, "batch seq"],
    mask: Float[Tensor, "batch seq"] | Int[Tensor, "batch seq"],
    *,
    kind: DistillLoss = "forward_kl",
    temperature: float = 2.0,
    alpha: float = 0.9,
    beta: float = 0.5,
    num_tokens: float | None = None,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""]]:
    """``alpha * divergence + (1 - alpha) * cross-entropy``, averaged over masked tokens."""
    m = mask.to(torch.float32)
    denom = (
        m.sum().clamp(min=1.0)
        if num_tokens is None
        else torch.tensor(max(float(num_tokens), 1.0), device=m.device)
    )
    div = token_divergence(
        student_logits, teacher_logits.detach(), kind, temperature, beta
    )
    div = (div * m).sum() / denom
    ce = F.cross_entropy(
        student_logits.reshape(-1, student_logits.size(-1)).float(),
        targets.reshape(-1).long(),
        reduction="none",
    ).view(targets.shape)
    ce = (ce * m).sum() / denom
    return alpha * div + (1.0 - alpha) * ce, div, ce


def shift_for_next_token(
    logits: Float[Tensor, "batch seq vocab"],
    tokens: Int[Tensor, "batch seq"],
    loss_mask: Tensor,
) -> tuple[Float[Tensor, "batch steps vocab"], Int[Tensor, "batch steps"], Tensor]:
    """Line up packed SFT rows: position ``t`` predicts token ``t + 1``."""
    return logits[:, :-1, :], tokens[:, 1:], loss_mask[:, 1:]
