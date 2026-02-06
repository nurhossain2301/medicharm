import torch
import torch.nn as nn
from einops import rearrange

from mamba_ssm import Mamba

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=6, embed_dim=128, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv1d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, T)
        x = self.proj(x)          # (B, D, T')
        x = x.transpose(1, 2)     # (B, T', D)
        return x

class TSMambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, expand=2, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            expand=expand
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D)
        residual = x
        x = self.norm(x)
        x = self.mamba(x)
        x = self.dropout(x)
        return x + residual

class TSMambaIMU(nn.Module):
    def __init__(
        self,
        in_channels=6,
        num_classes=3,          # change to 1 for regression
        embed_dim=128,
        depth=6,
        patch_size=16
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            patch_size=patch_size
        )

        self.blocks = nn.ModuleList([
            TSMambaBlock(embed_dim)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # Global temporal pooling
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Head
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        """
        x: (B, C, T) = (B, 6, 12000)
        """
        x = self.patch_embed(x)   # (B, T', D)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        # Pool over time
        x = x.transpose(1, 2)     # (B, D, T')
        x = self.pool(x).squeeze(-1)  # (B, D)

        out = self.head(x)
        return out

if __name__=="__main__":
    # Example input
    B = 8
    x = torch.randn(B, 6, 12000)

    model = TSMambaIMU(
        in_channels=6,
        num_classes=3,      # Low / Medium / High
        embed_dim=128,
        depth=6,
        patch_size=16
    )

    y = model(x)
    print(y.shape)  # (B, 3)
