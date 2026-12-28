"""Production DDP/BF16 training runtime for public TALA configurations."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..baseline_config import BaselineConfig
from ..config import TALAConfig
from ..data.packed import ShuffledPackedTokenStream, ddp_global_token_mean_loss, masked_loss_sum, rank_microbatch_indices
from ..paper_config import PaperModelConfig, build_loop_paper_model, build_nonloop_paper_model, load_loop_paper_config, load_nonloop_paper_config
from .checkpoint import load_checkpoint, save_checkpoint
from .schedule import WSDConfig, learning_rate_for_step


@dataclass(frozen=True)
class RuntimeConfig:
    total_steps: int
    warmup_steps: int
    decay_start_step: int
    peak_lr: float
    final_lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip: float
    global_batch_size: int
    micro_batch_size: int
    gradient_accumulation: int
    precision: str
    resume_from_step: int | None = None
    resume_from_positions: int | None = None
    ddp_bucket_cap_mb: int | None = None
    static_graph: bool = False


def _science(raw: dict[str, Any]) -> dict[str, Any]:
    return raw.get("science", raw.get("training", raw))


def resolve_runtime(raw: dict[str, Any], *, world_size: int, max_steps: int | None, global_batch_size: int | None, micro_batch_size: int | None) -> RuntimeConfig:
    science = _science(raw)
    training = raw.get("training", {})
    schedule = raw.get("schedule", science.get("schedule", {}))
    batching = raw.get("batching", science.get("batching", {}))
    optimizer = raw.get("optimizer", science.get("optimizer", {}))
    continuation = raw.get("continuation", science.get("continuation", {}))
    endpoint = (science.get("endpoints") or raw.get("endpoints") or [{}])[0]

    configured_total = endpoint.get(
        "updates_total",
        schedule.get(
            "final_update",
            training.get("total_updates", science.get("total_updates", 10)),
        ),
    )
    total = int(max_steps if max_steps is not None else configured_total)
    configured_warmup = schedule.get(
        "warmup_updates",
        schedule.get(
            "warmup_updates_original_10b",
            training.get("warmup_updates", science.get("warmup_updates", min(2, total))),
        ),
    )
    warmup = int(configured_warmup)
    decay_start = int(endpoint.get(
        "branch_at_update",
        schedule.get(
            "stable_end_update",
            training.get("stable_end_update", science.get("stable_end_update", max(warmup, int(total * 0.9)))),
        ),
    ))
    if max_steps is not None and total <= decay_start:
        warmup = min(warmup, max(0, total // 4))
        decay_start = max(warmup, total - max(1, total // 4))
    distributed = raw.get("distributed", science.get("distributed", {}))
    micro = int(
        micro_batch_size
        if micro_batch_size is not None
        else batching.get("micro_batch_size", distributed.get("micro_batch_size", 1))
    )
    configured_global = int(
        batching.get(
            "global_batch_sequences",
            training.get(
                "global_batch_size",
                science.get("global_batch_size", distributed.get("global_batch_assertion", 128)),
            ),
        )
    )
    global_batch = int(global_batch_size if global_batch_size is not None else configured_global)
    divisor = world_size * micro
    if global_batch % divisor:
        raise ValueError(f"global batch {global_batch} is not divisible by world_size*micro_batch={divisor}")
    accumulation = global_batch // divisor
    configured_world = batching.get("world_size")
    configured_accumulation = batching.get("gradient_accumulation")
    if (
        configured_world is not None
        and int(configured_world) == world_size
        and configured_accumulation is not None
        and int(configured_accumulation) != accumulation
    ):
        raise ValueError(
            "resolved gradient accumulation disagrees with the paper config: "
            f"computed={accumulation} configured={configured_accumulation}"
        )
    resume_from_step = continuation.get(
        "parent_completed_update", schedule.get("parent_completed_update")
    )
    resume_from_positions = training.get("parent_processed_positions")
    peak_lr = float(optimizer.get("lr", schedule.get("resume_lr", 6e-4)))
    final_lr = float(optimizer.get("end_lr", schedule.get("final_lr", 6e-5)))
    if schedule.get("final_lr") is not None and not np.isclose(final_lr, float(schedule["final_lr"])):
        raise ValueError("optimizer end_lr and schedule final_lr disagree")
    bucket_cap = distributed.get("ddp_bucket_cap_mb")
    return RuntimeConfig(
        total_steps=total, warmup_steps=warmup, decay_start_step=decay_start,
        peak_lr=peak_lr, final_lr=final_lr,
        betas=tuple(float(x) for x in optimizer.get("betas", (0.9, 0.95))),
        eps=float(optimizer.get("eps", 1e-8)), weight_decay=float(optimizer.get("weight_decay", 0.1)),
        grad_clip=float(optimizer.get("grad_clip", 1.0)), global_batch_size=global_batch,
        micro_batch_size=micro, gradient_accumulation=accumulation,
        precision=str(training.get("precision", science.get("precision", "bf16"))),
        resume_from_step=(int(resume_from_step) if resume_from_step is not None else None),
        resume_from_positions=(int(resume_from_positions) if resume_from_positions is not None else None),
        ddp_bucket_cap_mb=int(bucket_cap) if bucket_cap is not None else None,
        static_graph=bool(distributed.get("static_graph", False)),
    )


def _validate_resume_payload(payload: dict[str, Any], runtime: RuntimeConfig) -> None:
    required = {
        "model", "optimizer", "completed_step", "consumed_positions",
        "cpu_rng_state", "cuda_rng_states", "data_cursor",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"resume checkpoint is missing full-state fields: {missing}")
    completed_step = int(payload["completed_step"])
    consumed_positions = int(payload["consumed_positions"])
    if runtime.resume_from_step is not None and completed_step != runtime.resume_from_step:
        raise ValueError(
            f"continuation requires completed_step={runtime.resume_from_step}, got {completed_step}"
        )
    if runtime.resume_from_positions is not None and consumed_positions != runtime.resume_from_positions:
        raise ValueError(
            "continuation processed-position cursor mismatch: "
            f"expected={runtime.resume_from_positions} got={consumed_positions}"
        )
    cursor = payload["data_cursor"]
    if not isinstance(cursor, dict) or int(cursor.get("global_sequence", -1)) != completed_step * runtime.global_batch_size:
        raise ValueError("checkpoint data cursor does not match completed_step and global batch")


def load_model_config(raw: dict[str, Any], *, backend: str, initialization_artifact_root: Path | None = None) -> tuple[PaperModelConfig, bool]:
    if (
        "science" not in raw
        and "resolved_runtime" not in raw
        and "model" not in raw
        and isinstance(raw.get("architecture"), str)
    ):
        architecture = raw.get("architecture")
        if architecture in ("tala", "tala_swa"):
            return dataclasses.replace(TALAConfig.from_dict(raw), backend=backend), True
        return dataclasses.replace(BaselineConfig.from_dict(raw), backend=backend), True
    science = raw.get("science", raw)
    if int(science.get("loops", 1)) > 1:
        return dataclasses.replace(load_loop_paper_config(raw), backend=backend), True
    config = load_nonloop_paper_config(raw, initialization_artifact_root=initialization_artifact_root)
    return (dataclasses.replace(config, backend=backend) if hasattr(config, "backend") else config), False


def build_training_model(config: PaperModelConfig, looped: bool) -> nn.Module:
    return build_loop_paper_model(config) if looped else build_nonloop_paper_model(config)


def optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 else decay).append(parameter)
    identifiers = [id(parameter) for parameter in (*decay, *no_decay)]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError("a shared parameter was placed in the optimizer twice")
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def warm_start(folder, model_config, backend, device):
    """Validate all architecture fields, including settings invisible in the weights."""
    from ..release import load_pretrained

    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("--init-from needs a local bundle. Run tala-models path MODEL_ID first.")
    model = load_pretrained(folder, backend=backend, device="cpu")
    if type(model.config) is not type(model_config) or model.config != model_config:
        raise ValueError("warm-start model configuration differs from the training recipe")
    if device is None:
        return
    return model.to(device).train()


def train(*, raw: dict[str, Any], data_manifest: Path, output_dir: Path, backend: str, max_steps: int | None, global_batch_size: int | None, micro_batch_size: int | None, save_every: int, log_every: int, resume: Path | None, initialization_artifact_root: Path | None = None, cpu_reference: bool = False, init_from: Path | None = None) -> None:
    if init_from is not None and resume is not None:
        raise ValueError("choose a fresh optimizer or --resume, not both")
    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1")); local = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if cpu_reference:
        if distributed or backend != "reference":
            raise ValueError("--cpu-reference requires one process and --backend reference")
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("production training requires CUDA. Use --cpu-reference --backend reference for a CPU test.")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    if distributed:
        dist.init_process_group("nccl")
    runtime = resolve_runtime(raw, world_size=world, max_steps=max_steps, global_batch_size=global_batch_size, micro_batch_size=micro_batch_size)
    if runtime.precision.lower() not in ("bf16", "bfloat16"):
        raise ValueError("the validated production path uses BF16")
    model_config, looped = load_model_config(raw, backend=backend, initialization_artifact_root=initialization_artifact_root)
    if cpu_reference:
        runtime = dataclasses.replace(runtime, precision="fp32")
    seed = int(_science(raw).get("seed", getattr(model_config, "initialization_seed", 0)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    stream = ShuffledPackedTokenStream(data_manifest, "train")
    if stream.context != int(getattr(model_config, "context_length")):
        raise ValueError(f"data context {stream.context} != model context {getattr(model_config, 'context_length')}")
    if init_from is not None:
        if runtime.resume_from_step is not None:
            raise ValueError("this paper continuation requires --resume with its complete parent state")
        model = warm_start(init_from, model_config, backend, device)
    else:
        model = build_training_model(model_config, looped).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(optimizer_groups(model, runtime.weight_decay), lr=runtime.peak_lr, betas=runtime.betas, eps=runtime.eps, fused=not cpu_reference)
    completed_step = 0; consumed_positions = 0
    if runtime.resume_from_step is not None and resume is None:
        raise ValueError(
            "this continuation configuration requires --resume from the registered "
            f"full-state parent at update {runtime.resume_from_step}"
        )
    if resume is not None:
        # RNG states are serialized as CPU ByteTensors and must remain on CPU
        # when passed back to PyTorch's RNG API. Model and optimizer loading
        # move tensor state to the parameter device as needed.
        payload = load_checkpoint(resume, map_location="cpu")
        _validate_resume_payload(payload, runtime)
        model.load_state_dict(payload["model"], strict=True); optimizer.load_state_dict(payload["optimizer"])
        completed_step = int(payload["completed_step"]); consumed_positions = int(payload["consumed_positions"])
        torch.set_rng_state(payload["cpu_rng_state"].cpu())
        cuda_states = payload["cuda_rng_states"]
        if cpu_reference:
            if (cuda_states or payload.get("training_contract") != dataclasses.asdict(runtime)
                    or payload.get("model_config") != dataclasses.asdict(model_config)
                    or consumed_positions != completed_step * runtime.global_batch_size * stream.context
                    or payload.get("cpu_stream_identity") != stream.identity):
                raise ValueError("CPU resume requires a matching full-state CPU run and data identity")
        else:
            if not cuda_states:
                raise ValueError("cannot resume a CPU fixture on CUDA")
            state_index = rank if len(cuda_states) == world else local
            torch.cuda.set_rng_state(cuda_states[state_index].cpu(), device=device)
    if distributed:
        model = DDP(
            model, device_ids=[local], broadcast_buffers=False,
            gradient_as_bucket_view=True, find_unused_parameters=False,
            bucket_cap_mb=runtime.ddp_bucket_cap_mb, static_graph=runtime.static_graph,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule = WSDConfig(runtime.peak_lr, runtime.final_lr, runtime.warmup_steps, runtime.decay_start_step, runtime.total_steps)
    if rank == 0:
        if init_from is not None:
            from ..hub import sha256
            (output_dir / "warm_start.json").write_text(json.dumps({
                "initial_weight_sha256": sha256(init_from / "model.safetensors"),
                "optimizer": "fresh", "start_step": 0, "start_cursor": 0
            }, indent=2) + "\n")
        (output_dir / "resolved_runtime.json").write_text(json.dumps({"model": dataclasses.asdict(model_config), "training": dataclasses.asdict(runtime), "parameter_count": parameter_count, "backend": backend, "data": stream.identity, "world_size": world, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": None if cpu_reference else torch.cuda.get_device_name(device)}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    model.train(); tokens_per_update = runtime.global_batch_size * stream.context
    for zero in range(completed_step, runtime.total_steps):
        started = time.perf_counter(); step = zero + 1; learning_rate = learning_rate_for_step(schedule, step)
        for group in optimizer.param_groups: group["lr"] = learning_rate
        batches = []; local_valid = 0
        for indices in rank_microbatch_indices(zero, rank, world, runtime.micro_batch_size, runtime.gradient_accumulation):
            batch = stream.batch([index % len(stream) for index in indices]); batches.append(batch); local_valid += int(batch["loss_mask"].sum())
        valid = torch.tensor(float(local_valid), dtype=torch.float64, device=device)
        if distributed: dist.all_reduce(valid)
        optimizer.zero_grad(set_to_none=True); numerator_total = torch.zeros((), dtype=torch.float64, device=device)
        for micro, cpu_batch in enumerate(batches):
            batch = {name: value.to(device, non_blocking=True) for name, value in cpu_batch.items()}
            synchronize = model.no_sync() if distributed and micro + 1 < len(batches) else contextlib.nullcontext()
            precision = contextlib.nullcontext() if cpu_reference else torch.autocast("cuda", dtype=torch.bfloat16)
            with synchronize, precision:
                logits = model(batch["input_ids"], batch["segment_ids"], batch["position_ids"])
                numerator, _ = masked_loss_sum(logits, batch["targets"], batch["loss_mask"])
                loss = ddp_global_token_mean_loss(numerator, valid, world)
            loss.backward(); numerator_total += numerator.detach().double()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), runtime.grad_clip)
        if not torch.isfinite(gradient_norm): raise FloatingPointError(f"non-finite gradient at update {step}")
        optimizer.step()
        if distributed: dist.all_reduce(numerator_total)
        consumed_positions += tokens_per_update
        if not cpu_reference:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        row = {"completed_step": step, "processed_positions": consumed_positions, "valid_targets": int(valid), "train_nll": float(numerator_total / valid), "learning_rate": learning_rate, "gradient_norm_before_clip": float(gradient_norm), "step_seconds": elapsed, "positions_per_second": tokens_per_update / elapsed, "backend": backend}
        if rank == 0 and (step <= 3 or step % log_every == 0 or step == runtime.total_steps):
            _append_jsonl(output_dir / "metrics.jsonl", row); print(json.dumps(row, sort_keys=True), flush=True)
        if step % save_every == 0 or step == runtime.total_steps:
            if distributed: dist.barrier()
            local_cuda_rng = None if cpu_reference else torch.cuda.get_rng_state(device).to(device)
            if distributed:
                gathered_cuda_rng = (
                    [torch.empty_like(local_cuda_rng) for _ in range(world)]
                    if rank == 0 else None
                )
                dist.gather(local_cuda_rng, gather_list=gathered_cuda_rng, dst=0)
            else:
                gathered_cuda_rng = [] if cpu_reference else [local_cuda_rng]
            if rank == 0:
                save_checkpoint(output_dir / f"checkpoint-step-{step:08d}.pt", {"format": "tala_training_v2", **({"cpu_stream_identity": stream.identity} if cpu_reference else {}), "model_config": dataclasses.asdict(model_config), "training_contract": dataclasses.asdict(runtime), "model": _unwrap(model).state_dict(), "optimizer": optimizer.state_dict(), "completed_step": step, "consumed_positions": consumed_positions, "cpu_rng_state": torch.get_rng_state(), "cuda_rng_states": [state.cpu() for state in gathered_cuda_rng], "data_cursor": {"global_sequence": step * runtime.global_batch_size}})
            if distributed: dist.barrier()
    if distributed: dist.destroy_process_group()


def dry_run(raw: dict[str, Any], *, backend: str, initialization_artifact_root: Path | None) -> dict[str, Any]:
    config, looped = load_model_config(raw, backend=backend, initialization_artifact_root=initialization_artifact_root)
    with torch.device("meta"):
        model = build_training_model(config, looped)
    return {"status": "OK", "model_type": type(model).__name__, "looped": looped, "backend": backend, "parameter_count": sum(parameter.numel() for parameter in model.parameters()), "config": dataclasses.asdict(config)}
