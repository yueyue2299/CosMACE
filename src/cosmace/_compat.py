"""Import before e3nn / mace: e3nn 0.4.4 loads its constants with torch.load, which under torch >= 2.6
(weights_only=True by default) needs `slice` on the allow-list."""
import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])
