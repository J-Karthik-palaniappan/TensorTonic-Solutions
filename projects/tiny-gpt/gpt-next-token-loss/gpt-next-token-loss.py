import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    logits = logits.flatten(start_dim=0, end_dim=1)
    targets = targets.flatten(start_dim=0, end_dim=1)

    mask = targets != -1
    logits = logits[mask]
    targets = targets[mask]
    if targets.numel() == 0:
        return 0.0

    B, V = logits.shape
    
    mx = torch.max(logits, dim=-1, keepdims=True).values
    logits = logits - mx

    num = logits[range(B), targets]
    den = torch.sum(torch.exp(logits), dim=-1)
    loss = torch.log(den) - num

    return torch.mean(loss).item()