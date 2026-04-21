import torch
import torch.nn as nn
import torch.nn.functional as F

from modules_ZID import ResidualBlock, AttentionFusionBlock, UpsampleBlock, HFEM_ZID, LGCB


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super(SinusoidalTimeEmbedding, self).__init__()
        self.dim = dim

    def forward(self, t_step):
        if t_step is None:
            raise ValueError("t_step must be provided for diffusion training.")
        device = t_step.device
        half_dim = self.dim // 2
        scale = torch.log(torch.tensor(10000.0, device=device)) / max(half_dim - 1, 1)
        freq = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -scale)
        emb = t_step.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LightweightConditionalUNet(nn.Module):
    def __init__(self, in_channels=3, cond_channels=512, base_channels=32, time_dim=64):
        super(LightweightConditionalUNet, self).__init__()

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(time_dim * 2, time_dim * 2),
        )

        self.cond_in = nn.Conv2d(cond_channels, base_channels, kernel_size=1, bias=False)
        self.cond_mid = nn.Conv2d(cond_channels, base_channels * 2, kernel_size=1, bias=False)

        self.enc1 = ConvBlock(in_channels + base_channels, base_channels)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.mid = ConvBlock(base_channels * 2, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1, bias=False)

        self.time_to_l1 = nn.Linear(time_dim * 2, base_channels)
        self.time_to_mid = nn.Linear(time_dim * 2, base_channels * 2)

    def forward(self, noisy_haze, t_step, condition):
        if noisy_haze is None:
            raise ValueError("noisy_haze must be provided for diffusion training.")
        if t_step is None:
            raise ValueError("t_step must be provided for diffusion training.")

        b = noisy_haze.shape[0]
        t_emb = self.time_embed(t_step)

        cond_l1 = F.interpolate(condition, size=noisy_haze.shape[-2:], mode="bilinear", align_corners=False)
        cond_l1 = self.cond_in(cond_l1)
        x = torch.cat([noisy_haze, cond_l1], dim=1)

        e1 = self.enc1(x)
        e1 = e1 + self.time_to_l1(t_emb).view(b, -1, 1, 1)

        d1 = self.down1(e1)
        cond_mid = F.interpolate(condition, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = d1 + self.cond_mid(cond_mid)
        mid = self.mid(d1)
        mid = mid + self.time_to_mid(t_emb).view(b, -1, 1, 1)

        u1 = self.up1(mid)
        u1 = torch.cat([u1, e1], dim=1)
        u1 = self.dec1(u1)
        u1 = u1 + self.time_to_l1(t_emb).view(b, -1, 1, 1)
        return self.out(u1)


class ZID_Net(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=32):
        super(ZID_Net, self).__init__()

        self.encoder_init = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.encoder_blocks = nn.ModuleList()
        current_channels = base_channels
        for _ in range(4):
            self.encoder_blocks.append(nn.Sequential(
                ResidualBlock(current_channels),
                nn.Conv2d(current_channels, current_channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(current_channels * 2),
                nn.LeakyReLU(0.2, inplace=True),
            ))
            current_channels *= 2

        self.bottleneck = ResidualBlock(current_channels)
        self.global_context_blocks = nn.Sequential(
            LGCB(current_channels),
            LGCB(current_channels),
        )

        self.pph_diffusion = LightweightConditionalUNet(
            in_channels=3, cond_channels=current_channels, base_channels=base_channels
        )

        self.decoder_blocks = nn.ModuleList()
        decoder_channels = [base_channels * 8, base_channels * 4, base_channels * 2, base_channels]
        for i in range(4):
            if i == 0:
                d_input_channels = current_channels
                s_h_channels = base_channels * (2 ** (3 - i))
            else:
                d_input_channels = decoder_channels[i - 1]
                s_h_channels = decoder_channels[i]

            self.decoder_blocks.append(nn.Sequential(
                UpsampleBlock(d_input_channels, s_h_channels),
                AttentionFusionBlock(s_h_channels, s_h_channels, s_h_channels, s_h_channels),
            ))

        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        self.hfem = HFEM_ZID(
            in_channels=in_channels,
            base_channels=base_channels,
            color_high_freq=True,
            use_cslm=True,
        )

    def forward(self, x, x_high, t_step=None, noisy_haze=None):
        s_features = []
        s = self.encoder_init(x)
        s_features.append(s)
        for block in self.encoder_blocks:
            s = block(s)
            s_features.append(s)

        f_bottle = s_features.pop()
        f_bottle = self.bottleneck(f_bottle)
        f_bottle = self.global_context_blocks(f_bottle)

        h_features = self.hfem(x_high)
        d = f_bottle

        for i in range(4):
            s_i = s_features[-(i + 1)]
            h_i = h_features[-(i + 1)]
            upsampled_d = self.decoder_blocks[i][0](d)

            target_hw = s_i.shape[2:]
            if upsampled_d.shape[2:] != target_hw:
                upsampled_d = F.interpolate(upsampled_d, size=target_hw, mode='bilinear', align_corners=False)
            if h_i.shape[2:] != target_hw:
                h_i = F.interpolate(h_i, size=target_hw, mode='bilinear', align_corners=False)

            d = self.decoder_blocks[i][1](upsampled_d, s_i, h_i)

        j_e = self.output_conv(d)

        aux_output = None
        if self.training and noisy_haze is not None and t_step is not None:
            aux_output = self.pph_diffusion(noisy_haze, t_step, condition=f_bottle)

        return j_e, aux_output
