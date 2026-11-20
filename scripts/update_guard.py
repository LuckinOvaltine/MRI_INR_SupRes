"""Check actual parameter changes, including zero-gradient Adam momentum steps."""
import torch


class UpdateGuard:
    def __init__(self, limit=3):
        self.limit = limit
        self.streak = 0

    def step(self, optimizer):
        params = [p for group in optimizer.param_groups for p in group['params'] if p.requires_grad]
        before = [p.detach().clone() for p in params]
        optimizer.step()
        with torch.no_grad():
            delta = torch.stack([(p-old).abs().amax() for p,old in zip(params,before)]).amax().item()
        if not (0 <= delta < float('inf')):
            raise FloatingPointError(f'Nonfinite parameter change: {delta}')
        self.streak = self.streak + 1 if delta == 0 else 0
        if self.streak >= self.limit:
            raise RuntimeError(f'{self.streak} consecutive zero parameter updates')
        return delta
