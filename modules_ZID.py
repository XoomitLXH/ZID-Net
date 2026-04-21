import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class SELayer(nn.Module):
    def __init__(self, channel, reduction=8):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class AttentionFusionBlock(nn.Module):
    def __init__(self, channel_d, channel_s, channel_h, out_channels):
        super(AttentionFusionBlock, self).__init__()
        self.conv_cat = nn.Conv2d(channel_d + channel_s + channel_h, out_channels, kernel_size=1, bias=False)
        self.se_layer = SELayer(out_channels)
        self.residual_block = ResidualBlock(out_channels)

    def forward(self, d_feat, s_feat, h_feat):
        f_concat = torch.cat([d_feat, s_feat, h_feat], dim=1)
        f_concat = self.conv_cat(f_concat)
        f_weighted = self.se_layer(f_concat)
        out = self.residual_block(f_weighted)
        return out


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpsampleBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AdaptiveFrequencyMask(nn.Module):
    def __init__(self, channels, reduction=8, spatial_kernel_size=7):
        super(AdaptiveFrequencyMask, self).__init__()
        hidden = max(channels // reduction, 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=spatial_kernel_size, padding=spatial_kernel_size // 2, bias=False
        )
        self.spatial_sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape

        channel_attn = self.avg_pool(x).view(b, c)
        channel_attn = self.channel_fc(channel_attn).view(b, c, 1, 1)

        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = self.spatial_sigmoid(self.spatial_conv(torch.cat([avg_map, max_map], dim=1)))

        soft_mask = torch.sigmoid(channel_attn * spatial_attn)
        return x * soft_mask


class LGCB(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.0):
        super(LGCB, self).__init__()
        hidden_dim = int(dim * ffn_expansion_factor)

        # MDTA-style projections: 1x1 conv + 3x3 depth-wise conv
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1))

        # Lightweight GDFN
        self.ffn_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=False)
        self.ffn_dw = nn.Conv2d(
            hidden_dim * 2, hidden_dim * 2, kernel_size=3, padding=1, groups=hidden_dim * 2, bias=False
        )
        self.ffn_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w

        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = torch.chunk(qkv, chunks=3, dim=1)

        q = q.reshape(b, c, n)
        k = k.reshape(b, c, n)
        v = v.reshape(b, c, n)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed attention on channel dimension -> (B, C, C)
        attn = torch.matmul(k, q.transpose(-1, -2)) * self.temperature
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).reshape(b, c, h, w)
        out = self.project_out(out)

        x = x + out

        ffn = self.ffn_dw(self.ffn_in(x))
        ffn_a, ffn_b = torch.chunk(ffn, chunks=2, dim=1)
        ffn = F.gelu(ffn_a) * ffn_b
        ffn = self.ffn_out(ffn)
        return x + ffn


class HFEM_ZID(nn.Module):
    def __init__(self, in_channels=3, base_channels=32, color_high_freq=True, use_cslm=True):
        super(HFEM_ZID, self).__init__()
        self.color_high_freq = color_high_freq
        self.use_cslm = use_cslm

        self.hfem_init = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        if self.color_high_freq:
            self.color_aware_conv = nn.Sequential(
                nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=False),
                nn.InstanceNorm2d(base_channels),
                nn.LeakyReLU(0.2, inplace=True),
            )

        if self.use_cslm:
            self.afm = AdaptiveFrequencyMask(base_channels)

        self.hfem_down_blocks = nn.ModuleList()
        current_channels = base_channels
        for _ in range(4):
            self.hfem_down_blocks.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, current_channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.InstanceNorm2d(current_channels * 2),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            current_channels *= 2

    def forward(self, x_high):
        h_features = []
        h = self.hfem_init(x_high)

        if self.color_high_freq:
            h = self.color_aware_conv(h)
            if self.use_cslm:
                h = self.afm(h)

        h_features.append(h)

        for block in self.hfem_down_blocks:
            h = block(h)
            h_features.append(h)

        _ = h_features.pop()
        return h_features
