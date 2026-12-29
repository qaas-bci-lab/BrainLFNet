"""BrainLFNet: source-conditioned residual multiscale 3D U-Net."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels):
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConv3d(nn.Module):
    """Two-convolution residual block with GroupNorm and GELU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        groups = _group_count(int(out_channels))
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.shortcut = (
            nn.Identity()
            if int(in_channels) == int(out_channels)
            else nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        nn.init.zeros_(self.norm2.weight)

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.gelu(x + residual)


class DilatedContext3d(nn.Module):
    """Residual multiscale context module at the coarsest resolution."""

    def __init__(self, channels):
        super().__init__()
        channels = int(channels)
        branch_channels = max(channels // 4, 1)
        branch_groups = min(
            _group_count(branch_channels), max(branch_channels // 2, 1)
        )
        branches = []
        for dilation in (1, 2, 4, 8):
            layers = [
                nn.Conv3d(channels, branch_channels, kernel_size=1, bias=False),
                nn.GroupNorm(branch_groups, branch_channels),
                nn.GELU(),
            ]
            if dilation > 1:
                layers.extend([
                    nn.Conv3d(
                        branch_channels,
                        branch_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        groups=branch_channels,
                        bias=False,
                    ),
                    nn.GroupNorm(branch_groups, branch_channels),
                    nn.GELU(),
                ])
            branches.append(nn.Sequential(*layers))
        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv3d(branch_channels * len(branches), channels, 1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self, x):
        context = self.fuse(torch.cat([branch(x) for branch in self.branches], 1))
        return F.gelu(x + context)


class SourceConditionedDecoderStage3d(nn.Module):
    """Decoder stage with same-scale active/reference source injection."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.refine = ResidualConv3d(
            skip_channels + out_channels + 2, out_channels
        )

    def forward(self, coarse, skip, source_map):
        upsampled = self.upsample(coarse)
        if upsampled.shape[-3:] != skip.shape[-3:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[-3:], mode="trilinear",
                align_corners=False,
            )
        if source_map.shape[-3:] != skip.shape[-3:]:
            source_map = F.adaptive_max_pool3d(
                source_map, output_size=skip.shape[-3:]
            )
        return self.refine(torch.cat([upsampled, skip, source_map], dim=1))


class BrainLFNet(nn.Module):
    """Predict one three-component leadfield column from anatomy and sources.

    Input channels are six tissue one-hot maps followed by binary masks for
    the active and fixed-reference electrodes. Source maps are max-pooled and
    re-injected throughout the encoder and decoder hierarchy.
    """

    def __init__(
        self,
        in_channels=8,
        out_channels=3,
        base_channels=16,
    ):
        super().__init__()
        if int(in_channels) != 8:
            raise ValueError("BrainLFNet requires six tissue and two source channels")
        base = int(base_channels)
        if base <= 0:
            raise ValueError("base_channels must be positive")
        widths = [base, 2 * base, 4 * base, 8 * base, 16 * base]
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.electrode_pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList([
            ResidualConv3d(in_channels, widths[0]),
            ResidualConv3d(widths[0] + 2, widths[1]),
            ResidualConv3d(widths[1] + 2, widths[2]),
            ResidualConv3d(widths[2] + 2, widths[3]),
            ResidualConv3d(widths[3] + 2, widths[4]),
        ])
        self.context = DilatedContext3d(widths[4])
        self.decoders = nn.ModuleList([
            SourceConditionedDecoderStage3d(widths[4], widths[3], widths[3]),
            SourceConditionedDecoderStage3d(widths[3], widths[2], widths[2]),
            SourceConditionedDecoderStage3d(widths[2], widths[1], widths[1]),
            SourceConditionedDecoderStage3d(widths[1], widths[0], widths[0]),
        ])
        self.output_projection = nn.Conv3d(widths[0], out_channels, kernel_size=1)

    @staticmethod
    def sample_queries(field, query_ijk):
        if query_ijk.ndim != 3 or query_ijk.shape[-1] != 3:
            raise ValueError(f"query_ijk must be [B,N,3], got {tuple(query_ijk.shape)}")
        indices = query_ijk.long()
        spatial_shape = field.new_tensor(field.shape[-3:], dtype=torch.long)
        if bool(((indices < 0) | (indices >= spatial_shape)).any()):
            raise ValueError("query_ijk contains indices outside the dense field")
        batch = torch.arange(field.shape[0], device=field.device)[:, None]
        return field[
            batch, :, indices[..., 0], indices[..., 1], indices[..., 2]
        ]

    def forward_dense(self, volume):
        if volume.ndim != 5 or volume.shape[1] != 8:
            raise ValueError(f"Expected [B,8,D,H,W], got {tuple(volume.shape)}")

        source_maps = [volume[:, 6:8]]
        for _ in range(4):
            source_maps.append(self.electrode_pool(source_maps[-1]))

        skips = []
        x = volume
        for level, encoder in enumerate(self.encoders):
            if level > 0:
                x = torch.cat([x, source_maps[level]], dim=1)
            x = encoder(x)
            if level < len(self.encoders) - 1:
                skips.append(x)
                x = self.pool(x)

        x = self.context(x)
        for decoder, skip, source_map in zip(
            self.decoders, reversed(skips), reversed(source_maps[:-1])
        ):
            x = decoder(x, skip, source_map)
        return self.output_projection(x)

    def forward(self, volume, query_ijk=None):
        field = self.forward_dense(volume)
        return field if query_ijk is None else self.sample_queries(field, query_ijk)


def build_brainlfnet(**kwargs):
    """Construct the released BrainLFNet architecture."""
    return BrainLFNet(**kwargs)
