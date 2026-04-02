from __future__ import annotations

import torch
import torch.nn as nn


def knn_indices(query_xyz: torch.Tensor, src_xyz: torch.Tensor, k: int) -> torch.Tensor:
    """
    query_xyz: [B, Nq, 3]
    src_xyz:   [B, Ns, 3]
    return:    [B, Nq, k]
    """
    d = torch.cdist(query_xyz, src_xyz)  # [B, Nq, Ns]
    _, idx = torch.topk(d, k=k, dim=-1, largest=False)
    return idx


def index_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    x:   [B, N, C]
    idx: [B, M, K]
    out: [B, M, K, C]
    """
    B, N, C = x.shape
    _, M, K = idx.shape

    idx_exp = idx.unsqueeze(-1).expand(B, M, K, C)
    x_exp = x.unsqueeze(1).expand(B, M, N, C)
    out = torch.gather(x_exp, 2, idx_exp)
    return out


def index_points_1d(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    x:   [B, N, C]
    idx: [B, M]
    out: [B, M, C]
    """
    B, N, C = x.shape
    _, M = idx.shape
    idx_exp = idx.unsqueeze(-1).expand(B, M, C)
    return torch.gather(x, 1, idx_exp)


class PointMixerLayer(nn.Module):
    def __init__(self, dim: int, k: int = 16, hidden_ratio: float = 2.0):
        super().__init__()
        self.k = k

        hidden = int(dim * hidden_ratio)

        self.pos_mlp = nn.Sequential(
            nn.Linear(3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        self.val_proj = nn.Linear(dim, dim)

        self.weight_mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )

        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        xyz: [B, N, 3]
        x:   [B, N, C]
        """
        idx = knn_indices(xyz, xyz, self.k)              # [B, N, K]
        xn = index_points(x, idx)                        # [B, N, K, C]
        xyzn = index_points(xyz, idx)                    # [B, N, K, 3]

        rel_xyz = xyzn - xyz.unsqueeze(2)                # [B, N, K, 3]
        pos = self.pos_mlp(rel_xyz)                      # [B, N, K, C]

        v = self.val_proj(xn) + pos                      # [B, N, K, C]

        center = x.unsqueeze(2).expand_as(v)             # [B, N, K, C]
        w_in = torch.cat([center, v], dim=-1)            # [B, N, K, 2C]
        w = self.weight_mlp(w_in)                        # [B, N, K, C]
        w = torch.softmax(w, dim=2)

        mixed = torch.sum(w * v, dim=2)                  # [B, N, C]
        out = self.out_proj(mixed)

        return self.norm(x + out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class MixerBlock(nn.Module):
    def __init__(self, dim: int, k: int = 16, mlp_ratio: float = 2.0):
        super().__init__()
        self.token = PointMixerLayer(dim, k=k, hidden_ratio=mlp_ratio)
        self.ffn = FeedForward(dim, mlp_ratio=mlp_ratio)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = self.token(xyz, x)
        x = self.ffn(x)
        return x


class TransitionDown(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, stride: int = 4, k: int = 16):
        super().__init__()
        self.stride = stride
        self.k = k

        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, xyz: torch.Tensor, x: torch.Tensor):
        """
        xyz: [B, N, 3]
        x:   [B, N, C]
        """
        B, N, _ = xyz.shape
        M = max(N // self.stride, 1)

        idx_ds = torch.arange(0, N, self.stride, device=xyz.device)
        idx_ds = idx_ds[:M]
        idx_ds = idx_ds.unsqueeze(0).expand(B, -1)       # [B, M]

        new_xyz = index_points_1d(xyz, idx_ds)           # [B, M, 3]

        k_eff = min(self.k, N)
        idx = knn_indices(new_xyz, xyz, k_eff)           # [B, M, K]
        xn = index_points(x, idx)                        # [B, M, K, C]

        new_x = xn.mean(dim=2)                           # [B, M, C]
        new_x = self.proj(new_x)
        new_x = self.norm(new_x)

        return new_xyz, new_x


class TransitionUp(nn.Module):
    def __init__(self, coarse_dim: int, skip_dim: int, out_dim: int):
        super().__init__()
        self.coarse_proj = nn.Linear(coarse_dim, out_dim)
        self.skip_proj = nn.Linear(skip_dim, out_dim)
        self.fuse = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        fine_xyz: torch.Tensor,
        fine_x: torch.Tensor,
        coarse_xyz: torch.Tensor,
        coarse_x: torch.Tensor,
    ) -> torch.Tensor:
        """
        fine_xyz:   [B, Nf, 3]
        fine_x:     [B, Nf, Cf]
        coarse_xyz: [B, Nc, 3]
        coarse_x:   [B, Nc, Cc]
        """
        idx = knn_indices(fine_xyz, coarse_xyz, k=1).squeeze(-1)   # [B, Nf]
        up_x = index_points_1d(coarse_x, idx)                      # [B, Nf, Cc]

        up_x = self.coarse_proj(up_x)
        skip_x = self.skip_proj(fine_x)

        x = up_x + skip_x
        x = self.fuse(x)
        x = self.norm(x)
        return x


class Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        base_dim: int = 64,
        k: int = 16,
    ):
        super().__init__()
        self.k = k

        self.stem = nn.Sequential(
            nn.Linear(in_channels + 3, base_dim),
            nn.ReLU(inplace=True),
            nn.Linear(base_dim, base_dim),
        )

        self.enc1 = nn.ModuleList([
            MixerBlock(base_dim, k=k),
            MixerBlock(base_dim, k=k),
        ])

        self.down1 = TransitionDown(base_dim, base_dim * 2, stride=4, k=k)
        self.enc2 = nn.ModuleList([
            MixerBlock(base_dim * 2, k=k),
            MixerBlock(base_dim * 2, k=k),
        ])

        self.down2 = TransitionDown(base_dim * 2, base_dim * 4, stride=4, k=k)
        self.enc3 = nn.ModuleList([
            MixerBlock(base_dim * 4, k=k),
            MixerBlock(base_dim * 4, k=k),
        ])

        self.down3 = TransitionDown(base_dim * 4, base_dim * 8, stride=4, k=k)
        self.bottleneck = nn.ModuleList([
            MixerBlock(base_dim * 8, k=k),
            MixerBlock(base_dim * 8, k=k),
        ])

        self.up3 = TransitionUp(base_dim * 8, base_dim * 4, base_dim * 4)
        self.dec3 = nn.ModuleList([
            MixerBlock(base_dim * 4, k=k),
            MixerBlock(base_dim * 4, k=k),
        ])

        self.up2 = TransitionUp(base_dim * 4, base_dim * 2, base_dim * 2)
        self.dec2 = nn.ModuleList([
            MixerBlock(base_dim * 2, k=k),
            MixerBlock(base_dim * 2, k=k),
        ])

        self.up1 = TransitionUp(base_dim * 2, base_dim, base_dim)
        self.dec1 = nn.ModuleList([
            MixerBlock(base_dim, k=k),
            MixerBlock(base_dim, k=k),
        ])

        self.head = nn.Sequential(
            nn.Linear(base_dim, base_dim),
            nn.ReLU(inplace=True),
            nn.Linear(base_dim, num_classes),
        )

    def forward(self, points: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """
        points: [B, N, 3]
        feats:  [B, N, C]
        """
        x0 = torch.cat([points, feats], dim=-1)
        x0 = self.stem(x0)

        p1, x1 = points, x0
        for blk in self.enc1:
            x1 = blk(p1, x1)

        p2, x2 = self.down1(p1, x1)
        for blk in self.enc2:
            x2 = blk(p2, x2)

        p3, x3 = self.down2(p2, x2)
        for blk in self.enc3:
            x3 = blk(p3, x3)

        p4, x4 = self.down3(p3, x3)
        for blk in self.bottleneck:
            x4 = blk(p4, x4)

        x = self.up3(p3, x3, p4, x4)
        for blk in self.dec3:
            x = blk(p3, x)

        x = self.up2(p2, x2, p3, x)
        for blk in self.dec2:
            x = blk(p2, x)

        x = self.up1(p1, x1, p2, x)
        for blk in self.dec1:
            x = blk(p1, x)

        return self.head(x)   # [B, N, num_classes]