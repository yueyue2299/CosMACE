"""The CosMACE network: electrostatic potential V (volt) at COSMO-cavity points of a molecule.

    f      = MACE-OMol node features (frozen; positions, elements, total charge Q, multiplicity 1)
    x0     = SoftCap(W f)                                    equivariant projection onto 64 x (0e + 1o + 2e)
    x      = x0 + up(adapter(down(x0)))                      2 MACE interaction + product layers, element-agnostic
    q, p, Θ = heads(x),  Σ q = Q                             latent atomic charges, dipoles, quadrupoles
    u_m    = Σ_i R(r_mi) w(r_mi) [x_i contracted with Y_l(r̂_mi)]   probe coupling, atoms within r_c = 5 Å of point m
    V_m    = readout(post(u_m)) + φ_m^mp                     φ^mp = screened multipole potential of (q, p, Θ),
                                                             all atoms (no cutoff): carries the long-range field
V is defined up to a molecule-wide constant (trained with a free offset); every derived quantity of this package
(screening charges, σ, E_diel) is exactly invariant to that constant.
"""
import hashlib
import math
from importlib import resources

import torch
import torch.nn as nn

from . import _compat  # noqa: F401  (before e3nn)
from e3nn import o3
from mace.modules.blocks import (EquivariantProductBasisBlock, NonLinearDipoleReadoutBlock, NonLinearReadoutBlock,
                                 RadialEmbeddingBlock, RealAgnosticResidualInteractionBlock)
from mace.modules.gate import GatedEquivariantBlock
from mace.modules.wrapper_ops import get_layout

from .constants import KE_VOLT_ANGSTROM
from .omol import OmolFeaturizer, radius_graph

WEIGHTS_FILE = "cosmace.pt"
WEIGHTS_SHA256 = "6bf314bdb1f993c1600daaad37844b42638c74f4f5b3961798edc958cc5e8c58"


class SoftCap(nn.Module):
    """Equivariant soft cap of every (channel, l) block: x -> x (1 + (rms/τ)^4)^(-1/4), τ learnable per irrep block."""

    def __init__(self, irreps, tau0=4.0):
        super().__init__()
        irreps = o3.Irreps(irreps)
        self.sl, i = [], 0
        for mul, ir in irreps:
            self.sl.append((i, i + mul * ir.dim, mul, ir.dim)); i += mul * ir.dim
        self.theta = nn.Parameter(torch.full((len(self.sl),), math.log(math.exp(tau0) - 1.0)))

    def forward(self, x):
        tau = nn.functional.softplus(self.theta)
        out = []
        for j, (a, b, mul, d) in enumerate(self.sl):
            blk = x[:, a:b].reshape(x.shape[0], mul, d)
            rms = (blk.pow(2).mean(-1, keepdim=True) + 1e-12).sqrt()
            blk = blk * (1.0 + (rms / tau[j]) ** 4.0).pow(-1.0 / 4.0)
            out.append(blk.reshape(x.shape[0], mul * d))
        return torch.cat(out, dim=-1)


class QuadrupoleHead(nn.Module):
    """Gated equivariant readout to one traceless quadrupole (1 x 2e)."""

    def __init__(self, irreps_in, mlp_irreps, gate):
        super().__init__()
        gated = o3.Irreps([(mul, ir) for mul, ir in o3.Irreps(mlp_irreps) if ir.l == 2 and ir.p == 1])
        gates = o3.Irreps([(mul, "0e") for mul, _ in gated])
        self.equivariant_nonlin = GatedEquivariantBlock(irreps_scalars=o3.Irreps(""), act_scalars=[],
                                                        irreps_gates=gates, act_gates=[gate] * len(gates),
                                                        irreps_gated=gated, layout=get_layout(None))
        self.linear_1 = o3.Linear(irreps_in, self.equivariant_nonlin.irreps_in.simplify())
        self.linear_2 = o3.Linear(self.equivariant_nonlin.irreps_out, o3.Irreps("1x2e"))

    def forward(self, x):
        return self.linear_2(self.equivariant_nonlin(self.linear_1(x)))


class GaussianRBF(nn.Module):
    def __init__(self, K, rho_max):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, rho_max, K))
        width = rho_max / (K - 1)
        self.beta = 1.0 / (width * width)

    def forward(self, rho):
        d = rho.unsqueeze(-1) - self.centers
        return torch.exp(-self.beta * d * d)


class ProbeCoupling(nn.Module):
    """Atom -> cavity-point message: s_cl = Σ_M x_clM Y_lM(r̂) / √(2l+1), m_cl = w(r) R_cl(r) s_cl."""

    def __init__(self, irreps, n_rbf, radial_hidden, out_dim, lmax=2):
        super().__init__()
        irreps = o3.Irreps(irreps)
        self.C = irreps.count(o3.Irrep(0, 1))
        self.lmax = lmax
        self.sl = irreps.slices()[:lmax + 1]
        self.sh = o3.SphericalHarmonics(o3.Irreps("+".join(f"1x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(lmax + 1))),
                                        normalize=True, normalization="component")
        self.mlp_rad = nn.Sequential(nn.Linear(n_rbf, radial_hidden), nn.SiLU(),
                                     nn.Linear(radial_hidden, (lmax + 1) * self.C))
        self.post = nn.Sequential(nn.Linear((lmax + 1) * self.C, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim),
                                  nn.SiLU())

    def contract(self, x, a, diff):
        Y = self.sh(diff)
        s = []
        for l in range(self.lmax + 1):
            xl = x[:, self.sl[l]]
            if l == 0:
                s.append(xl[a])
            else:
                d = 2 * l + 1
                s.append((xl.reshape(-1, self.C, d)[a] * Y[:, l * l:(l + 1) ** 2].unsqueeze(1)).sum(-1) / math.sqrt(d))
        return torch.cat(s, dim=-1)

    def messages(self, x, a, diff, e, w):
        return self.mlp_rad(e) * w.unsqueeze(-1) * self.contract(x, a, diff)


class CosMACE(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = self.config = dict(config)
        hid = o3.Irreps(c["hidden_irreps"])
        self.register_buffer("atomic_numbers", torch.tensor(c["atomic_numbers"], dtype=torch.int64))
        self.r_max = float(c["r_max"])
        self.radial_embedding = RadialEmbeddingBlock(r_max=c["r_max"], num_bessel=c["num_bessel"],
                                                     num_polynomial_cutoff=c["num_polynomial_cutoff"],
                                                     radial_type="bessel")
        sh_irreps = o3.Irreps.spherical_harmonics(c["max_ell"])
        self.spherical_harmonics = o3.SphericalHarmonics(sh_irreps, normalize=True, normalization="component")
        gate = nn.SiLU()
        self.q_head = NonLinearReadoutBlock(irreps_in=hid, MLP_irreps=o3.Irreps(c["MLP_irreps"]), gate=gate,
                                            irrep_out=o3.Irreps("1x0e"))
        self.p_head = NonLinearDipoleReadoutBlock(hid, o3.Irreps(c["p_head_mlp_irreps"]), gate, dipole_only=True)
        self.Q_head = QuadrupoleHead(hid, c["Q_head_mlp_irreps"], gate)
        self.omol_proj = o3.Linear(o3.Irreps(c["omol_irreps"]), hid)
        ad = c["adapter"]
        Ca = ad["channels"]
        a_irreps = o3.Irreps(f"{Ca}x0e+{Ca}x1o+{Ca}x2e")
        tgt = (sh_irreps * Ca).sort()[0].simplify()
        self.ad_down = o3.Linear(hid, a_irreps)
        self.ad_inter, self.ad_prod = nn.ModuleList(), nn.ModuleList()
        for _ in range(ad["layers"]):
            self.ad_inter.append(RealAgnosticResidualInteractionBlock(
                node_attrs_irreps=o3.Irreps("1x0e"), node_feats_irreps=a_irreps, edge_attrs_irreps=sh_irreps,
                edge_feats_irreps=o3.Irreps(f"{self.radial_embedding.out_dim}x0e"), target_irreps=tgt,
                hidden_irreps=a_irreps, avg_num_neighbors=c["avg_num_neighbors"], radial_MLP=ad["radial_MLP"]))
            self.ad_prod.append(EquivariantProductBasisBlock(node_feats_irreps=tgt, target_irreps=a_irreps,
                                                             correlation=ad["correlation"], num_elements=1,
                                                             use_sc=True))
        self.ad_up = o3.Linear(a_irreps, hid)
        self.ad_caps = nn.ModuleList([SoftCap(a_irreps, c["feat_norm_tau"]) for _ in range(ad["layers"])])
        self.caps = nn.ModuleList([SoftCap(hid, c["feat_norm_tau"])])
        self.rbf = GaussianRBF(c["K"], c["rho_max"])
        self.probe = ProbeCoupling(hid, c["K"], c["probe"]["radial_hidden"], c["hidden"], c["probe"]["lmax"])
        self.readout = nn.Linear(c["hidden"], 1)
        self.sh_mp = o3.SphericalHarmonics(o3.Irreps("1x1o+1x2e"), normalize=True, normalization="component")
        self.cutoff, self.eps, self.r_scale = float(c["cutoff"]), float(c["eps"]), float(c["r_scale"])
        self.screen_sigma = float(c["screen_sigma"])
        self.featurizer = None          # OmolFeaturizer, attached by load_cosmace (not part of the state dict)
        self.pair_chunk = 262_144       # atom-point pairs per probe step (memory cap)
        self.mp_max_pairs = 1_000_000   # atom-point pairs per far-field block (memory cap; bitwise-identical result)
        self._u_max = 10.0

    # ---------------------------------------------------------------- atoms
    def encode(self, f, pos, total_charge):
        """Latent atomic multipoles from MACE-OMol features f (N, 19456): (x, q, p, Θ)."""
        x = self.caps[0](self.omol_proj(f))
        ei = radius_graph(pos, self.r_max)
        node_attrs = torch.ones(pos.shape[0], 1, device=pos.device, dtype=torch.float32)
        src, dst = ei
        vectors = (pos[dst] - pos[src]).to(torch.float32)
        lengths = torch.norm(vectors, dim=-1, keepdim=True)
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(lengths, node_attrs, ei, self.atomic_numbers)
        h = self.ad_down(x)
        for inter, prod, cap in zip(self.ad_inter, self.ad_prod, self.ad_caps):
            h, sc = inter(node_attrs=node_attrs, node_feats=h, edge_attrs=edge_attrs, edge_feats=edge_feats,
                          edge_index=ei, cutoff=cutoff, first_layer=False, lammps_class=None, lammps_natoms=None)
            h = cap(prod(node_feats=h, sc=sc, node_attrs=node_attrs))
        x = x + self.ad_up(h)
        q = self.q_head(x).squeeze(-1)
        Q = torch.tensor(float(total_charge), dtype=q.dtype, device=q.device)
        q = q - (q.sum() - Q) / q.numel()                       # Σ q = Q exactly
        return x, q, self.p_head(x), self.Q_head(x)

    # ---------------------------------------------------------------- points
    def _envelope(self, r):
        x = r / self.cutoff
        env = 1.0 - 21.0 * x ** 5 + 35.0 * x ** 6 - 15.0 * x ** 7
        return torch.where(r < self.cutoff, env, torch.zeros_like(r))

    @torch.no_grad()
    def _cutoff_pairs(self, rs, ra, max_block=4_000_000):
        rc = self.cutoff + 1e-3
        si, ai = [], []
        step = max(1, max_block // max(1, ra.shape[0]))
        for c0 in range(0, rs.shape[0], step):
            d = torch.cdist(rs[c0:c0 + step], ra, compute_mode="donot_use_mm_for_euclid_dist")
            nz = (d < rc).nonzero()
            si.append(nz[:, 0] + c0); ai.append(nz[:, 1])
        return torch.cat(si), torch.cat(ai)

    def probe_embedding(self, rs, ra, x):
        U = torch.zeros(rs.shape[0], self.probe.post[0].in_features, device=ra.device, dtype=ra.dtype)
        si, ai = self._cutoff_pairs(rs, ra)
        for c0 in range(0, si.shape[0], self.pair_chunk):
            s_c, a_c = si[c0:c0 + self.pair_chunk], ai[c0:c0 + self.pair_chunk]
            diff = rs[s_c] - ra[a_c]
            r = torch.norm(diff, dim=-1)
            w = self._envelope(r + self.eps)
            U = U.index_add(0, s_c, self.probe.messages(x, a_c, diff, self.rbf(r / self.r_scale), w))
        if self._u_max is not None:
            U = U * torch.clamp(self._u_max / torch.linalg.norm(U, dim=1).clamp_min(1e-30), max=1.0).unsqueeze(-1)
        return self.probe.post(U)

    def _screened_radial(self, r):
        """G = erf(a r)/r, a = 1/(√2 σ): R0 = G, R1 = −G', R2 = G'' − G'/r."""
        a = 1.0 / (math.sqrt(2.0) * self.screen_sigma)
        r2 = r * r
        E = torch.erf(a * r)
        Ep = (2.0 * a / math.sqrt(math.pi)) * torch.exp(-(a * a) * r2)
        Epp = -(4.0 * a ** 3 / math.sqrt(math.pi)) * r * torch.exp(-(a * a) * r2)
        return E / r, E / r2 - Ep / r, Epp / r - 3.0 * Ep / r2 + 3.0 * E / (r2 * r)

    def multipole_potential(self, rs, ra, q, p_sh, Q_sh):
        """φ^mp [V] = k_e Σ_i [q_i R0 + (p_i·r̂) R1 + r̂ᵀΘ_i r̂ R2 / 3] over all atoms, in blocks of points."""
        out = torch.empty(rs.shape[0], device=ra.device, dtype=ra.dtype)
        step = max(1, self.mp_max_pairs // max(1, ra.shape[0]))
        for s0 in range(0, rs.shape[0], step):
            d = rs[s0:s0 + step].unsqueeze(1) - ra.unsqueeze(0)
            r = torch.norm(d, dim=-1) + self.eps
            R0, R1, R2 = self._screened_radial(r)
            Y = self.sh_mp(d.reshape(-1, 3)).view(d.shape[0], d.shape[1], 8)
            t = q * R0
            t = t + (Y[..., :3] * p_sh).sum(-1) * (R1 / math.sqrt(3.0))
            t = t + (Y[..., 3:] * Q_sh).sum(-1) * (R2 / 3.0)
            out[s0:s0 + step] = KE_VOLT_ANGSTROM * t.sum(dim=1)
        return out

    # ---------------------------------------------------------------- full
    def check_inputs(self, Z, total_charge, allow_untrained_elements=False):
        """Closed-shell singlet (even electron count) and, unless allowed, only the elements of the training data."""
        Z = [int(z) for z in Z]
        if float(total_charge) != int(round(float(total_charge))):
            raise ValueError("total charge must be an integer")
        if (sum(Z) - int(round(float(total_charge)))) % 2:
            raise ValueError("odd number of electrons: CosMACE covers closed-shell singlets only")
        extra = sorted(set(Z) - set(self.config["atomic_numbers"]))
        if extra and not allow_untrained_elements:
            raise ValueError(f"atomic number(s) {extra} not in the training data of CosMACE "
                             f"({self.config['atomic_numbers']}); pass allow_untrained_elements=True to predict anyway")

    @torch.no_grad()
    def forward(self, Z, pos, total_charge, points, features=None, allow_untrained_elements=False):
        """Z (N,), pos (N, 3) Å, total charge Q (e), points (M, 3) Å -> V (M,) volt (up to a constant).
        features: precomputed MACE-OMol features (N, 19456), else computed with self.featurizer."""
        self.check_inputs(Z, total_charge, allow_untrained_elements)
        dev = self.readout.weight.device
        pos = torch.as_tensor(pos, dtype=torch.float32, device=dev)
        points = torch.as_tensor(points, dtype=torch.float32, device=dev)
        if features is None:
            if self.featurizer is None:
                raise RuntimeError("no MACE-OMol featurizer attached (use cosmace.load_cosmace)")
            features = self.featurizer(pos, Z, total_charge, 1)
        x, q, p_sh, Q_sh = self.encode(features.to(dev), pos, total_charge)
        V = self.readout(self.probe_embedding(points, pos, x)).squeeze(-1)
        return V + self.multipole_potential(points, pos, q, p_sh, Q_sh)


def _weights_path():
    return resources.files("cosmace").joinpath("data", WEIGHTS_FILE)


def load_cosmace(device="cpu", omol_path=None, strict_omol=False, featurizer=True) -> CosMACE:
    """CosMACE with its weights and (unless featurizer=False) the MACE-OMol featurizer, in eval mode."""
    with resources.as_file(_weights_path()) as p:
        raw = open(p, "rb").read()
        if hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"{WEIGHTS_FILE} does not match its recorded sha256")
        obj = torch.load(p, map_location="cpu", weights_only=True)
    if obj.get("format") != "cosmace-weights/1":
        raise ValueError(f"unknown weights format {obj.get('format')!r}")
    m = CosMACE(obj["config"])
    m.load_state_dict(obj["state_dict"], strict=True)
    m.eval().to(device)
    for prm in m.parameters():                 # inference only
        prm.requires_grad_(False)
    if featurizer:
        m.featurizer = OmolFeaturizer(omol_path, device, strict=strict_omol)
    return m
