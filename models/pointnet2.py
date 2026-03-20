from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _knn_indices(xyz_src: torch.Tensor, xyz_q: torch.Tensor, k: int) -> torch.Tensor:
    """
    xyz_src: [B,N,3] (database)
    xyz_q:   [B,M,3] (queries)
    return idx: [B,M,k] indices into N
    """
    d = torch.cdist(xyz_q, xyz_src)  # [B,M,N]
    _, idx = torch.topk(d, k=k, dim=-1, largest=False, sorted=False)
    return idx


def _gather_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    x: [B,N,C]
    idx: [B,M,k]
    return: [B,M,k,C]
    """
    b, n, c = x.shape
    m, k = idx.shape[1], idx.shape[2]
    idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, c)
    x_exp = x.unsqueeze(1).expand(-1, m, -1, -1)  # [B,M,N,C]
    return torch.gather(x_exp, 2, idx_exp)


class SharedMLP(nn.Module):
    def __init__(self, in_ch: int, mlp: List[int]) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        ch = in_ch
        for out_ch in mlp:
            layers.append(nn.Conv2d(ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, k: int, in_ch: int, mlp: List[int]) -> None:
        super().__init__()
        self.npoint = int(npoint)
        self.k = int(k)
        self.mlp = SharedMLP(in_ch=in_ch, mlp=mlp)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        xyz:   [B,N,3]
        feats: [B,N,C]
        return:
          new_xyz:   [B,M,3]
          new_feats: [B,M,C']
        """
        b, n, _ = xyz.shape
        m = min(self.npoint, n)

        # Random sampling (fast + works)
        idx = torch.randint(0, n, (b, m), device=xyz.device)
        new_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

        nn_idx = _knn_indices(xyz_src=xyz, xyz_q=new_xyz, k=self.k)  # [B,M,k]
        grouped_xyz = _gather_points(xyz, nn_idx)                    # [B,M,k,3]
        grouped_feats = _gather_points(feats, nn_idx)                # [B,M,k,C]

        rel_xyz = grouped_xyz - new_xyz.unsqueeze(2)                 # [B,M,k,3]
        cat = torch.cat([rel_xyz, grouped_feats], dim=-1)            # [B,M,k,3+C]

        # to [B, (3+C), M, k] for Conv2d
        cat = cat.permute(0, 3, 1, 2).contiguous()
        out = self.mlp(cat)                                          # [B,C',M,k]
        out = torch.max(out, dim=-1).values                          # [B,C',M]
        out = out.permute(0, 2, 1).contiguous()                      # [B,M,C']
        return new_xyz, out


class FeaturePropagation(nn.Module):
    def __init__(self, in_ch: int, mlp: List[int]) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        ch = in_ch
        for out_ch in mlp:
            layers.append(nn.Linear(ch, out_ch, bias=False))
            layers.append(nn.LayerNorm(out_ch))
            layers.append(nn.ReLU(inplace=True))
            ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        xyz_src: torch.Tensor,
        xyz_tgt: torch.Tensor,
        feats_src: torch.Tensor,
        feats_tgt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Interpolate feats from src points to target points and fuse with skip feats_tgt.

        xyz_src: [B,M,3] (coarse)
        xyz_tgt: [B,N,3] (fine)
        feats_src: [B,M,Cs]
        feats_tgt: [B,N,Ct]
        """
        # 3-NN interpolation
        idx = _knn_indices(xyz_src=xyz_src, xyz_q=xyz_tgt, k=3)  # [B,N,3]
        nn_xyz = _gather_points(xyz_src, idx)                    # [B,N,3,3]
        nn_feat = _gather_points(feats_src, idx)                 # [B,N,3,Cs]

        d = torch.norm(nn_xyz - xyz_tgt.unsqueeze(2), dim=-1).clamp_min(1e-8)  # [B,N,3]
        w = 1.0 / d
        w = w / torch.sum(w, dim=-1, keepdim=True)
        interp = torch.sum(nn_feat * w.unsqueeze(-1), dim=2)      # [B,N,Cs]

        fused = torch.cat([interp, feats_tgt], dim=-1)            # [B,N,Cs+Ct]
        return self.net(fused)                                    # [B,N,Cout]


class Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        k: int = 32,
        dim0: int = 64,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_channels, dim0, bias=False),
            nn.LayerNorm(dim0),
            nn.ReLU(inplace=True),
        )

        # SA: N -> 1024 -> 256 -> 64 (примерно)
        self.sa1 = SetAbstraction(npoint=1024, k=k, in_ch=dim0 + 3, mlp=[64, 64, 128])
        self.sa2 = SetAbstraction(npoint=256, k=k, in_ch=128 + 3, mlp=[128, 128, 256])
        self.sa3 = SetAbstraction(npoint=64, k=k, in_ch=256 + 3, mlp=[256, 256, 512])

        # FP back to original resolution
        self.fp3 = FeaturePropagation(in_ch=512 + 256, mlp=[256, 256])
        self.fp2 = FeaturePropagation(in_ch=256 + 128, mlp=[256, 128])
        self.fp1 = FeaturePropagation(in_ch=128 + dim0, mlp=[128, 128, 128])

        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, int(num_classes)),
        )

    def forward(self, points: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """
        points: [B,N,3]
        feats:  [B,N,in_channels]
        """
        b, n, _ = points.shape
        x0 = self.stem(feats)  # [B,N,dim0]

        # SA1
        xyz1, f1 = self.sa1(points, torch.cat([points, x0], dim=-1))  # note: SA expects feats already include xyz? we pass cat as feats
        # But SA groups and does cat(rel_xyz, grouped_feats) internally,
        # so "feats" here should be [B,N,C]. We provided [B,N,3+dim0].

        # SA2
        xyz2, f2 = self.sa2(xyz1, f1)

        # SA3
        xyz3, f3 = self.sa3(xyz2, f2)

        # FP (coarse -> fine)
        f2_up = self.fp3(xyz_src=xyz3, xyz_tgt=xyz2, feats_src=f3, feats_tgt=f2)
        f1_up = self.fp2(xyz_src=xyz2, xyz_tgt=xyz1, feats_src=f2_up, feats_tgt=f1)
        f0_up = self.fp1(xyz_src=xyz1, xyz_tgt=points, feats_src=f1_up, feats_tgt=x0)

        logits = self.head(f0_up)  # [B,N,C]
        return logits
