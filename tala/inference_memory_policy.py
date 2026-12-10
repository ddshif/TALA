"""Explicit experimental resource policy; the compact default preserves R3 limits.

This policy controls resource admission and execution planning, never arithmetic.
Measured whole-device phase peaks must still be audited by the caller.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MemoryPolicy:
    profile: str = "compact"
    total_device_limit_bytes: int = 70 * 2**30
    fixed_extra_cap_bytes: int = 128 * 2**20
    decode_workspace_cap_bytes: int = 256 * 2**20
    strict_requested_backend: bool = False
    safety_headroom_bytes: int = 128 * 2**20

    def __post_init__(self):
        if self.profile not in {"compact", "throughput_budgeted"}:
            raise ValueError("unknown inference memory profile")
        for name in ("total_device_limit_bytes", "fixed_extra_cap_bytes", "decode_workspace_cap_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive byte count")
        if self.total_device_limit_bytes > 70 * 2**30 or self.fixed_extra_cap_bytes > 128 * 2**20:
            raise ValueError("memory profile cannot exceed the total/fixed contract")
        if self.decode_workspace_cap_bytes > 4 * 2**30:
            raise ValueError("experimental workspace is limited to 4 GiB")
        if self.profile == "compact" and (self.fixed_extra_cap_bytes != 128 * 2**20 or
                                         self.decode_workspace_cap_bytes != 256 * 2**20):
            raise ValueError("compact preserves the original fixed and workspace caps")
        if type(self.strict_requested_backend) is not bool or self.safety_headroom_bytes < 0:
            raise ValueError("invalid strict-path/headroom policy")

    @classmethod
    def resolve(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        return cls(**value)

    def as_dict(self):
        return asdict(self)

    def check_total_estimate(self, device, *, additional_persistent_bytes, workspace_bytes,
                             additional_transient_bytes=0):
        # Called only during prefill, never inside a captured replay.
        import torch
        free, total = torch.cuda.mem_get_info(device)
        used = total - free
        predicted = (used + additional_persistent_bytes + additional_transient_bytes +
                     workspace_bytes + self.safety_headroom_bytes)
        receipt = dict(device_used_before_bank_bytes=used,
                       additional_persistent_bound_bytes=additional_persistent_bytes,
                       additional_transient_bound_bytes=additional_transient_bytes,
                       workspace_bound_bytes=workspace_bytes,
                       safety_headroom_bytes=self.safety_headroom_bytes,
                       total_estimated_bytes=predicted,
                       total_limit_bytes=self.total_device_limit_bytes)
        if predicted > self.total_device_limit_bytes:
            raise ValueError(f"TOTAL_ESTIMATED_LIMIT: {receipt}")
        return receipt


def workspace_limit(index):
    return getattr(index, "memory_policy", MemoryPolicy()).decode_workspace_cap_bytes


def unique_storage_bytes(tensors):
    """Bytes already resident before admission, keyed by real device/storage address."""
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())
