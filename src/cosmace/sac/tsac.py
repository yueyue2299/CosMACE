"""tSAC: the TeNNet-SAC segment-activity (Γ) predictor fine-tuned on COSMO protocol v5 surfaces, 10-member ensemble.

The network architecture below is that of TeNNet-SAC (Y. Yang, S.-T. Lin, J. Chem. Inf. Model. 2025,
doi:10.1021/acs.jcim.5c01804; MIT licence, https://github.com/yueyue2299/TeNNet-SAC, model `Prf_to_Seg_Model`);
the trunk weights are its public pretrained base, the ten output heads were
fine-tuned on VLE139 with protocol-v5 σ-profiles. ln Γ = ∂G/∂s of a learned excess function G(s, T) of the
area-weighted profile s = p(σ)·A on the 51 grid points σ = −0.025 … +0.025 e/Å².

    ln γ_i = mean over members [Σ_m s_i,m (ln Γ_S − ln Γ_i)_m] / 5.8447 + ln γ_i^SG
"""
from importlib import resources

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cosmosac import sg_combinatorial

F64 = torch.float64


class _ResidualBlock(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.fc1 = nn.Linear(n, n)
        self.fc2 = nn.Linear(n, n)

    def forward(self, x):
        return F.gelu(self.fc2(F.gelu(self.fc1(x))) + x)


class GammaTrunk(nn.Module):
    """TeNNet-SAC Prf_to_Seg_Model without its output head (state-dict names kept)."""

    def __init__(self, sig_dim=51, temp_hidden_dim=16, sig_hidden_dim=512, hidden_2_dim=256):
        super().__init__()
        self.model_sigma = nn.Sequential(nn.Linear(sig_dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                         nn.Linear(512, sig_hidden_dim), nn.GELU())
        self.bn_sig = nn.BatchNorm1d(sig_hidden_dim)
        self.temp_embedding = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, temp_hidden_dim), nn.ReLU())
        self.bn_t = nn.BatchNorm1d(temp_hidden_dim)
        self.model_combined = nn.Sequential(nn.Linear(sig_hidden_dim + temp_hidden_dim, 256), nn.GELU(),
                                            nn.Linear(256, hidden_2_dim), nn.GELU())
        self.bn2 = nn.BatchNorm1d(hidden_2_dim)
        self.res_block = _ResidualBlock(hidden_2_dim)

    def forward(self, s_norm, T):
        e = self.bn_sig(self.model_sigma(s_norm))
        t = self.bn_t(self.temp_embedding(1.0 / T.view(-1, 1)))
        return self.res_block(self.bn2(self.model_combined(torch.cat([e, t], -1))))


class TSAC:
    """Ensemble ln γ (float64, CPU). Profiles: p(σ)·A on the 101-point grid averaged with a_eff 5.962593 (as
    cosmace.predict returns them); only the central 51 points enter, so molecules with more than 0.1 % of their area
    outside ±0.025 e/Å² are refused."""

    def __init__(self):
        p = resources.files("cosmace").joinpath("data", "tsac-orca-1.0.pt")
        with resources.as_file(p) as f:
            obj = torch.load(f, map_location="cpu", weights_only=True)
        if obj.get("format") != "tsac-weights/1":
            raise ValueError(f"unknown tSAC weights format {obj.get('format')!r}")
        self.config = c = obj["config"]
        self.trunk = GammaTrunk(c["sig_dim"], **c["architecture"])
        self.trunk.load_state_dict(obj["trunk"], strict=True)
        self.trunk = self.trunk.to(F64).eval()
        for prm in self.trunk.parameters():
            prm.requires_grad_(False)
        heads = obj["heads"]
        self.W = [torch.stack([h[f"model_final.{i}.weight"] for h in heads]).to(F64) for i in (0, 2, 4)]
        self.B = [torch.stack([h[f"model_final.{i}.bias"] for h in heads]).to(F64) for i in (0, 2, 4)]
        self.M = len(heads)
        self.lo, self.hi = c["profile_bins"]

    def cut(self, prof101):
        p = np.asarray(prof101, float)
        s = p[self.lo:self.hi]
        out = 1.0 - s.sum() / p.sum()
        if out > self.config["out_of_range_max"]:
            raise ValueError(f"{out:.2%} of the cavity area lies outside ±0.025 e/Å² (tSAC limit 0.1 %)")
        return s

    def segment_lngamma(self, s, T):
        """ln Γ (members, n, 51) of profiles s (n, 51) Å² at T (n,) K."""
        n = s.shape[0]
        with torch.enable_grad():
            sig = s.detach().repeat(self.M, 1).requires_grad_(True)
            tot = sig.sum(1, keepdim=True)
            c = self.trunk(sig / tot, T.repeat(self.M)).view(self.M, n, -1)
            h = F.gelu(torch.einsum("mni,moi->mno", c, self.W[0]) + self.B[0][:, None, :])
            h = F.gelu(torch.einsum("mni,moi->mno", h, self.W[1]) + self.B[1][:, None, :])
            o = torch.einsum("mni,moi->mno", h, self.W[2]) + self.B[2][:, None, :]
            g = tot.view(self.M, n, 1) * o
            return torch.autograd.grad(g.sum(), sig)[0].view(self.M, n, -1)

    def lngamma(self, prof1, prof2, AV1, AV2, T, x1):
        """(ln γ1, ln γ2) of a binary mixture; same arguments as COSMOSAC2002.lngamma."""
        s1 = torch.tensor(self.cut(prof1), dtype=F64)[None, :]
        s2 = torch.tensor(self.cut(prof2), dtype=F64)[None, :]
        rows = torch.cat([x1 * s1 + (1.0 - x1) * s2, s1, s2], 0)
        g = self.segment_lngamma(rows, torch.full((3,), float(T), dtype=F64))
        gm, g1, g2 = g[:, 0], g[:, 1], g[:, 2]
        a = self.config["lngamma_aeff_A2"]
        r1 = float((s1 * (gm - g1)).sum(-1).mean()) / a
        r2 = float((s2 * (gm - g2)).sum(-1).mean()) / a
        comb = sg_combinatorial(x1, np.array([AV1[0], AV2[0]], float), np.array([AV1[1], AV2[1]], float),
                                self.config["sg_z"], self.config["sg_area_ref_A2"])
        return r1 + comb[0], r2 + comb[1]
