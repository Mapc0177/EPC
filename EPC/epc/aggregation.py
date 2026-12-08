"""Original six-feature detection-window residual aggregator."""
import numpy as np
from .windows import line_window_owners

def aggregator_class():
 import torch
 class EPCWindowAggregator(torch.nn.Module):
  def __init__(self):
   super().__init__();self.residual=torch.nn.Sequential(torch.nn.Linear(6,16),torch.nn.GELU(),torch.nn.Linear(16,1));torch.nn.init.zeros_(self.residual[-1].weight);torch.nn.init.zeros_(self.residual[-1].bias)
  def forward(self,x):return x[:,0]+self.residual(x).squeeze(-1)
 return EPCWindowAggregator


def window_summary(logits):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("Finite nonempty window logits required")
    return np.asarray([float(z[0]), float(z.max()), float(z.mean()),
                       float(np.logaddexp.reduce(np.sort(z)[-3:])),
                       float(z.std()), float(np.log1p(len(z)))])


def detection_plan(plan):
    """Detection alone caps at first 15 plus last window; ranking stays uncapped."""
    plan = dict(plan)
    if len(plan["windows"]) > 16:
        plan["windows"] = plan["windows"][:15] + plan["windows"][-1:]
        covered = {line + 1 for start, end in plan["windows"]
                   for hits in plan["mapping"][start:end] for line in hits}
        plan["valid_lines"] = set(plan["valid_lines"]) & covered
        plan["choices"], plan["witness"] = line_window_owners(
            plan["mapping"], plan["valid_lines"], plan["windows"])
    return plan
