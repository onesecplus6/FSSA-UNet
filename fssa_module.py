import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.conv_LL = nn.Conv2d(channels, channels, kernel_size=2,
                                  stride=2, groups=channels, bias=False)
        self.conv_LH = nn.Conv2d(channels, channels, kernel_size=2,
                                  stride=2, groups=channels, bias=False)
        self.conv_HL = nn.Conv2d(channels, channels, kernel_size=2,
                                  stride=2, groups=channels, bias=False)
        self.conv_HH = nn.Conv2d(channels, channels, kernel_size=2,
                                  stride=2, groups=channels, bias=False)

        self._init_fixed_weights(channels)

        for conv in [self.conv_LL, self.conv_LH, self.conv_HL, self.conv_HH]:
            conv.weight.requires_grad = False

    def _init_fixed_weights(self, C: int):
        ll_w = torch.ones(C, 1, 2, 2) / 4.0
        self.conv_LL.weight.data = ll_w

        lh_w = torch.tensor([[[[-1., -1.], [1., 1.]]]]).repeat(C, 1, 1, 1) / 4.0
        self.conv_LH.weight.data = lh_w

        hl_w = torch.tensor([[[[-1., 1.], [-1., 1.]]]]).repeat(C, 1, 1, 1) / 4.0
        self.conv_HL.weight.data = hl_w

        hh_w = torch.tensor([[[[1., -1.], [-1., 1.]]]]).repeat(C, 1, 1, 1) / 4.0
        self.conv_HH.weight.data = hh_w

    def forward(self, x: torch.Tensor):
        H, W = x.shape[2], x.shape[3]
        pad_h = 1 if H % 2 == 1 else 0
        pad_w = 1 if W % 2 == 1 else 0
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        LL = self.conv_LL(x)
        LH = self.conv_LH(x)
        HL = self.conv_HL(x)
        HH = self.conv_HH(x)

        return LL, LH, HL, HH


class HaarIWT(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.convT_LL = nn.ConvTranspose2d(channels, channels, kernel_size=2,
                                            stride=2, groups=channels, bias=False)
        self.convT_LH = nn.ConvTranspose2d(channels, channels, kernel_size=2,
                                            stride=2, groups=channels, bias=False)
        self.convT_HL = nn.ConvTranspose2d(channels, channels, kernel_size=2,
                                            stride=2, groups=channels, bias=False)
        self.convT_HH = nn.ConvTranspose2d(channels, channels, kernel_size=2,
                                            stride=2, groups=channels, bias=False)

        self._init_fixed_weights(channels)

        for conv in [self.convT_LL, self.convT_LH, self.convT_HL, self.convT_HH]:
            conv.weight.requires_grad = False

    def _init_fixed_weights(self, C: int):
        ll_w = torch.ones(C, 1, 2, 2)
        self.convT_LL.weight.data = ll_w

        lh_w = torch.tensor([[[[-1., -1.], [1., 1.]]]]).repeat(C, 1, 1, 1)
        self.convT_LH.weight.data = lh_w

        hl_w = torch.tensor([[[[-1., 1.], [-1., 1.]]]]).repeat(C, 1, 1, 1)
        self.convT_HL.weight.data = hl_w

        hh_w = torch.tensor([[[[1., -1.], [-1., 1.]]]]).repeat(C, 1, 1, 1)
        self.convT_HH.weight.data = hh_w

    def forward(self, LL: torch.Tensor, LH: torch.Tensor,
                HL: torch.Tensor, HH: torch.Tensor) -> torch.Tensor:
        return (self.convT_LL(LL) + self.convT_LH(LH) +
                self.convT_HL(HL) + self.convT_HH(HH))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.se(x)
        return x * weight


class SpatialAdapter(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        branch_out = channels // 3
        total_out = branch_out * 3

        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, branch_out, kernel_size=3, padding=1,
                      dilation=1, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(channels, branch_out, kernel_size=3, padding=3,
                      dilation=3, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(channels, branch_out, kernel_size=3, padding=5,
                      dilation=5, bias=False),
            nn.BatchNorm2d(branch_out),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(total_out, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)

        out = torch.cat([out1, out2, out3], dim=1)

        out = self.fusion(out)

        return x + out


class WaveletFreqAdapter(nn.Module):
    def __init__(self, channels: int, se_reduction: int = 4):
        super().__init__()
        self.dwt = HaarDWT(channels)
        self.iwt = HaarIWT(channels)

        self.se_LL = SEBlock(channels, reduction=se_reduction)
        self.se_LH = SEBlock(channels, reduction=se_reduction)
        self.se_HL = SEBlock(channels, reduction=se_reduction)
        self.se_HH = SEBlock(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H_orig, W_orig = x.shape[2], x.shape[3]

        LL, LH, HL, HH = self.dwt(x)

        LL = self.se_LL(LL)
        LH = self.se_LH(LH)
        HL = self.se_HL(HL)
        HH = self.se_HH(HH)

        out = self.iwt(LL, LH, HL, HH)

        if out.shape[2] != H_orig or out.shape[3] != W_orig:
            out = out[:, :, :H_orig, :W_orig]

        return out


class GatedFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, F_spatial: torch.Tensor, F_freq: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([F_spatial, F_freq], dim=1)

        G = self.gate_conv(concat)

        F_fused = G * F_spatial + (1.0 - G) * F_freq

        return F_fused


class FSSA(nn.Module):
    def __init__(self, channels: int, se_reduction: int = 4):
        super().__init__()

        self.spatial_adapter = SpatialAdapter(channels)

        self.freq_adapter = WaveletFreqAdapter(channels, se_reduction)

        self.gated_fusion = GatedFusion(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        F_spatial = self.spatial_adapter(x)

        F_freq = self.freq_adapter(x)

        F_fused = self.gated_fusion(F_spatial, F_freq)

        out = x + F_fused

        return out

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print("=" * 60)

    print("\n[1] Haar DWT/IWT reconstruction accuracy test")
    for C in [64, 144, 288]:
        dwt = HaarDWT(C).to(device)
        iwt = HaarIWT(C).to(device)
        x = torch.randn(2, C, 128, 128).to(device)
        LL, LH, HL, HH = dwt(x)
        recon = iwt(LL, LH, HL, HH)
        err = (x - recon).abs().max().item()
        print(f"  C={C:3d}: LL/LH/HL/HH={LL.shape}, recon error={err:.2e} (should be near 0)")

    print("\n[2] Odd-size handling test (via WaveletFreqAdapter)")
    for size in [87, 43, 21]:
        C = 64
        freq_adapter = WaveletFreqAdapter(C).to(device)
        x = torch.randn(2, C, size, size).to(device)
        out = freq_adapter(x)
        print(f"  Input={list(x.shape)} -> FreqAdapter Output={list(out.shape)}")
        assert out.shape[2] == size and out.shape[3] == size, \
            f"Size mismatch! {out.shape} vs expected (2, {C}, {size}, {size})"

    print("\n[3] FSSA full module test")
    for C in [72, 144, 288, 576]:
        fssa = FSSA(C).to(device)
        x = torch.randn(2, C, 88, 88).to(device)
        out = fssa(x)
        print(f"  C={C:3d}: Input={list(x.shape)} -> Output={list(out.shape)}")
        assert x.shape == out.shape, f"Shape mismatch!"

    print("\n[4] Parameter count")
    for C in [72, 144, 288, 576]:
        fssa = FSSA(C)
        total = sum(p.numel() for p in fssa.parameters())
        trainable = sum(p.numel() for p in fssa.parameters() if p.requires_grad)
        frozen = total - trainable
        print(f"  FSSA(C={C:3d}): Total={total:>8,}  |  Trainable={trainable:>8,}  |  Frozen={frozen:>8,}")

    print("\n" + "=" * 60)
    print("All tests passed!")
