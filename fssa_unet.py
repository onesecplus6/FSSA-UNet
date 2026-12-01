from typing import Dict, List, Optional, Set, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from lean_ckpt import (
    derivable_keys as _derivable_keys,
    split_state_dict as _split_state_dict,
    state_digest as _state_digest,
)
from sam2.build_sam import build_sam2
from sam2.modeling.backbones.hieradet import MultiScaleBlock
from decoder import FSSADecoder


class HieraAdapter(nn.Module):
    def __init__(self, block: nn.Module, bottleneck_dim: int = 32):
        super().__init__()
        self.block = block
        dim = cast(MultiScaleBlock, block).attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prompt = self.prompt_learn(x)
        x = x + prompt
        return self.block(x)


class FSSAUNet(nn.Module):
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_cfg: str = "sam2_hiera_l.yaml",
        enc_channels: Optional[List[int]] = None,
        use_adapter: bool = True,
        adapter_bottleneck: int = 32,
    ):
        super().__init__()

        if checkpoint_path:
            model = build_sam2(model_cfg, checkpoint_path)
        else:
            model = build_sam2(model_cfg)

        del model.sam_mask_decoder
        del model.sam_prompt_encoder
        del model.memory_encoder
        del model.memory_attention
        del model.mask_downsample
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.image_encoder.neck

        self.encoder = model.image_encoder.trunk

        if enc_channels is None:
            raw_channels = self.encoder.channel_list
            enc_channels = list(reversed(raw_channels))
        self.enc_channels = enc_channels
        print(f"[FSSAUNet] Encoder channels: {enc_channels} (shallow -> deep)")

        self.use_adapter = use_adapter
        self.adapter_bottleneck = adapter_bottleneck
        if use_adapter:
            self._freeze_encoder()
            self._wrap_with_adapters()
        else:
            self._freeze_encoder()

        self.decoder = FSSADecoder(encoder_channels=enc_channels)

        self._print_param_stats()

    def _wrap_with_adapters(self):
        blocks = []
        for block in self.encoder.blocks:
            blocks.append(HieraAdapter(block, bottleneck_dim=self.adapter_bottleneck))
        self.encoder.blocks = nn.Sequential(*blocks)

    def _freeze_encoder(self):
        for name, param in self.encoder.named_parameters():
            if "prompt_learn" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def _print_param_stats(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        print(f"[FSSAUNet] Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}")
        print(f"[FSSAUNet] Trainable ratio: {trainable / total * 100:.1f}%")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_adapter:
            features = self.encoder(x)
        else:
            with torch.no_grad():
                features = self.encoder(x)

        logits = self.decoder(features)

        return logits

    def derivable_keys(self) -> Set[str]:
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        return _derivable_keys(self.state_dict().keys(), trainable)

    def derivable_digest(self) -> str:
        state = self.state_dict()
        return _state_digest({k: state[k] for k in self.derivable_keys()})

    def lean_state_dict(self) -> Tuple[Dict[str, torch.Tensor], List[str], int]:
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        return _split_state_dict(self.state_dict(), trainable)

    def verify_derivable(self, digest: Optional[str], where: str = "checkpoint") -> bool:
        if not digest:
            print(f"[FSSAUNet] {where} has no stripped-trunk digest "
                  f"(legacy / unstripped checkpoint); skipping pretrained weight check.")
            return False

        actual = self.derivable_digest()
        if actual != digest:
            raise RuntimeError(
                "Frozen Hiera encoder mismatch: this checkpoint was produced from a different "
                f"SAM2 pretrained weight (recorded digest {digest[:16]}..., current {actual[:16]}...). "
                "Pass the --hiera_path / --sam2_checkpoint that was used for training."
            )
        return True

    @staticmethod
    def _remap_legacy_adapter_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        remapped = {}
        for k, v in state_dict.items():
            if k.startswith("encoder.blocks.") and ".block." not in k:
                parts = k.split(".")
                remapped_key = (
                    f"{parts[0]}.{parts[1]}.{parts[2]}.block."
                    f"{'.'.join(parts[3:])}"
                )
                remapped[remapped_key] = v
            else:
                remapped[k] = v
        return remapped

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if self.use_adapter and not any("prompt_learn" in k for k in state_dict.keys()):
            remapped = self._remap_legacy_adapter_keys(state_dict)
            if remapped != state_dict:
                print(
                    "[FSSAUNet] Detected legacy checkpoint without Hiera Adapter keys; "
                    "mapping encoder.blocks.* to encoder.blocks.*.block.* "
                    "(newly added Adapter weights remain at initialization)."
                )
            return super().load_state_dict(remapped, strict=False, **kwargs)

        current = self.state_dict()
        missing = set(current) - set(state_dict)
        if missing:
            derivable = self.derivable_keys()
            if not missing <= derivable:
                return super().load_state_dict(state_dict, strict=True, **kwargs)

            unexpected = set(state_dict) - set(current)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys in state_dict: {sorted(unexpected)[:8]}"
                )

            nbytes = sum(current[k].numel() * current[k].element_size() for k in missing)
            print(
                f"[FSSAUNet] Lean checkpoint: {len(missing)} frozen Hiera tensors "
                f"({nbytes / 2**20:.1f} MiB) not stored; taken from the SAM2 "
                f"pretrained weights loaded at construction."
            )
            strict = False

        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("FSSA-UNet Test")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to SAM2 checkpoint (optional for test)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print("=" * 60)

    print("\n[1] Building FSSA-UNet...")
    model = FSSAUNet(
        checkpoint_path=args.checkpoint,
        use_adapter=True,
    ).to(device)

    adapter_trainable = sum(
        p.numel() for p in model.encoder.parameters() if p.requires_grad
    )
    print(f"[2] Encoder trainable (Adapter) params: {adapter_trainable:,}")
    assert adapter_trainable > 0, "Hiera Adapter should be trainable!"

    print("\n[3] Forward pass test")
    x = torch.randn(2, 3, 352, 352).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
    print(f"  Input:  {list(x.shape)}")
    print(f"  Output: {list(logits.shape)}")
    print(f"  Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")

    probs = torch.sigmoid(logits)
    print(f"  Probs range:  [{probs.min().item():.4f}, {probs.max().item():.4f}]")

    if device == "cuda":
        print(f"\n[4] GPU Memory: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")

    print("\n" + "=" * 60)
    print("FSSA-UNet build & forward test passed!")
