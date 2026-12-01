from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Mapping, Set, Tuple

import torch

DIGEST_FIELD = "stripped_trunk_digest"
KEYS_FIELD = "stripped_trunk_keys"


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().to("cpu").contiguous()
    try:
        return t.numpy().tobytes()
    except TypeError:
        return t.reshape(-1).view(torch.uint8).numpy().tobytes()


def derivable_keys(all_keys: Iterable[str], trainable_names: Iterable[str] = ()) -> Set[str]:
    trainable = set(trainable_names)
    return {k for k in all_keys if k.startswith("encoder.") and k not in trainable}


def adapter_keys(all_keys: Iterable[str]) -> Set[str]:
    return {k for k in all_keys if ".prompt_learn." in k}


def state_digest(subset: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for k in sorted(subset):
        digest.update(k.encode("utf-8"))
        digest.update(b"=")
        digest.update(tensor_bytes(subset[k]))
        digest.update(b";")
    return digest.hexdigest()


def nbytes_of(tensor) -> int:
    return tensor.numel() * tensor.element_size() if torch.is_tensor(tensor) else 0


def split_state_dict(
    full: Mapping[str, torch.Tensor],
    trainable_names: Iterable[str] = (),
) -> Tuple[Dict[str, torch.Tensor], List[str], int]:
    dropped = sorted(derivable_keys(full.keys(), trainable_names))
    dropped_set = set(dropped)
    lean = {k: v for k, v in full.items() if k not in dropped_set}
    total = sum(nbytes_of(full[k]) for k in dropped)
    return lean, dropped, total
