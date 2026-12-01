import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from fssa_module import FSSA


class DecoderBottom(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.up(x)
        return x


class FSSADecoderLayer(nn.Module):
    def __init__(self, skip_channels: int, prev_channels: int,
                 mid_channels: int, out_channels: int):
        super().__init__()

        in_channels = skip_channels + prev_channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        self.fssa = FSSA(mid_channels)

        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, prev_up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = torch.cat([prev_up, skip], dim=1)

        x = self.conv1(x)

        x = self.fssa(x)

        x = self.conv2(x)

        x = self.up(x)

        return x


class OutputHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FSSADecoder(nn.Module):
    def __init__(self, encoder_channels: list, decoder_channels: Optional[list] = None):
        super().__init__()

        C1, C2, C3, C4 = encoder_channels

        if decoder_channels is None:
            d3_mid = C3
            d3_out = C3 // 2
            d2_mid = C2
            d2_out = C2 // 2
            d1_mid = C1
            d1_out = C1 // 2
        else:
            d3_mid, d3_out, d2_mid, d2_out, d1_mid, d1_out = decoder_channels

        self.bottom = DecoderBottom(in_channels=C4, out_channels=C3)

        self.layer3 = FSSADecoderLayer(
            skip_channels=C3,
            prev_channels=C3,
            mid_channels=d3_mid,
            out_channels=d3_out,
        )

        self.layer2 = FSSADecoderLayer(
            skip_channels=C2,
            prev_channels=d3_out,
            mid_channels=d2_mid,
            out_channels=d2_out,
        )

        self.layer1 = FSSADecoderLayer(
            skip_channels=C1,
            prev_channels=d2_out,
            mid_channels=d1_mid,
            out_channels=d1_out,
        )

        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.head = OutputHead(in_channels=d1_out, num_classes=1)

    def forward(self, features: list) -> torch.Tensor:
        E1, E2, E3, E4 = features

        d3_in = self.bottom(E4)

        d2_in = self.layer3(d3_in, E3)

        d1_in = self.layer2(d2_in, E2)

        d0 = self.layer1(d1_in, E1)

        d0 = self.final_up(d0)

        logits = self.head(d0)

        return logits

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print("=" * 60)

    enc_channels = [144, 288, 576, 1152]
    B, H, W = 2, 352, 352

    E1 = torch.randn(B, enc_channels[0], H // 4, W // 4).to(device)
    E2 = torch.randn(B, enc_channels[1], H // 8, W // 8).to(device)
    E3 = torch.randn(B, enc_channels[2], H // 16, W // 16).to(device)
    E4 = torch.randn(B, enc_channels[3], H // 32, W // 32).to(device)
    features = [E1, E2, E3, E4]

    decoder = FSSADecoder(encoder_channels=enc_channels).to(device)

    print("\n[1] Forward pass test")
    with torch.no_grad():
        logits = decoder(features)
    print(f"  Input: E1={list(E1.shape)}, E2={list(E2.shape)}, "
          f"E3={list(E3.shape)}, E4={list(E4.shape)}")
    print(f"  Output logits: {list(logits.shape)}")
    assert logits.shape == (B, 1, H, W), \
        f"Expected (B, 1, {H}, {W}), got {list(logits.shape)}"

    print("\n[2] Layer-wise shape trace")
    with torch.no_grad():
        d3_in = decoder.bottom(E4)
        print(f"  Decoder Bottom:  E4 {list(E4.shape)} -> D3_in {list(d3_in.shape)}")

        d2_in = decoder.layer3(d3_in, E3)
        print(f"  Decoder Layer 3: D3_in {list(d3_in.shape)} + E3 {list(E3.shape)}"
              f" -> D2_in {list(d2_in.shape)}")

        d1_in = decoder.layer2(d2_in, E2)
        print(f"  Decoder Layer 2: D2_in {list(d2_in.shape)} + E2 {list(E2.shape)}"
              f" -> D1_in {list(d1_in.shape)}")

        d0 = decoder.layer1(d1_in, E1)
        print(f"  Decoder Layer 1: D1_in {list(d1_in.shape)} + E1 {list(E1.shape)}"
              f" -> out {list(d0.shape)}")

        final = decoder.final_up(d0)
        print(f"  Final Upsample:  {list(d0.shape)} -> {list(final.shape)}")

        out = decoder.head(final)
        print(f"  Output Head:     {list(final.shape)} -> {list(out.shape)}")

    print("\n[3] Parameter count")
    total = sum(p.numel() for p in decoder.parameters())
    trainable = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"  Total params:    {total:>10,}")
    print(f"  Trainable:       {trainable:>10,}")
    print(f"  Frozen (DWT/IWT): {frozen:>10,}")

    for name, module in [
        ("Decoder Bottom", decoder.bottom),
        ("Decoder Layer 3", decoder.layer3),
        ("Decoder Layer 2", decoder.layer2),
        ("Decoder Layer 1", decoder.layer1),
        ("Output Head", decoder.head),
    ]:
        params = sum(p.numel() for p in module.parameters())
        print(f"    {name:20s}: {params:>10,}")

    print("\n" + "=" * 60)
    print("All tests passed!")
