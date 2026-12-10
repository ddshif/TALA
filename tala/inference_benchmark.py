"""Synchronized end-to-end benchmarking for prefill and true cached decode."""
import statistics
from threading import Event, Thread
import time

import torch


class PeakDeviceMemory:
    """Sample physical memory in addition to allocator high-water marks."""

    def __enter__(self):
        import pynvml
        self.nvml = pynvml
        self.nvml.nvmlInit()
        identifier = str(torch.cuda.get_device_properties(0).uuid)
        if not identifier.startswith("GPU-"):
            identifier = "GPU-"+identifier
        self.handle = self.nvml.nvmlDeviceGetHandleByUUID(identifier)
        self.used_at_start = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.untracked_at_start = max(0, self.used_at_start-torch.cuda.memory_reserved())
        self.peak = self.used_at_start
        self.stop = Event()
        self.monitor = Thread(target=self._sample, daemon=True)
        self.monitor.start()
        return self

    def _sample(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
            self.stop.wait(.02)

    def __exit__(self, *_):
        self.stop.set()
        self.monitor.join()
        self.peak = max(self.peak, self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
        self.nvml.nvmlShutdown()

    def stats(self):
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        return dict(peak_allocated=allocated, peak_reserved=reserved, sampled_device_peak=self.peak,
                    untracked_at_start=self.untracked_at_start,
                    conservative_device_peak=max(self.peak, reserved+self.untracked_at_start))


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[round((len(ordered)-1)*fraction)]


@torch.inference_mode()
def measure_request(decoder, ids, *, steps=128, timing_mode="eager"):
    """Prefill T-steps, then process steps new forced tokens one at a time."""
    batch, length = ids.shape
    if not 0 < steps < length:
        raise ValueError("expected positive prefill and decode lengths")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with PeakDeviceMemory() as prefill_memory:
        started = time.perf_counter()
        logits, cache = decoder.prefill(ids[:, :-steps], capacity=length)
        torch.cuda.synchronize()
        first_forward = time.perf_counter()-started
        first_token = logits.argmax(-1)
        torch.cuda.synchronize()
        ttft = time.perf_counter()-started
    if first_token.numel() != batch or cache.length != length-steps:
        raise RuntimeError("prefill did not write the complete history")
    if cache.compact_fallback_reason is not None:
        raise RuntimeError(f"benchmark cache fallback: {cache.compact_fallback_reason}")
    prefill_stats = prefill_memory.stats()
    decode = decoder.decode
    graph = {}
    if timing_mode=="graph":
        from .inference_graph import CapturedDecode
        torch.cuda.reset_peak_memory_stats()
        with PeakDeviceMemory() as capture_memory:
            capture_start = time.perf_counter()
            runner = CapturedDecode(decoder,cache,ids[:,length-steps:length-steps+1])
            torch.cuda.synchronize()
            graph["capture_seconds"] = time.perf_counter()-capture_start
        graph["capture_memory"] = capture_memory.stats()
        decode = runner.decode
    elif timing_mode!="eager":
        raise ValueError(f"unsupported timing mode: {timing_mode}")
    torch.cuda.reset_peak_memory_stats()
    timeline = [torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
    with PeakDeviceMemory() as decode_memory:
        decode_start = time.perf_counter()
        timeline[0].record()
        for step in range(length-steps, length):
            logits = (decode(ids[:,step:step+1]) if timing_mode=="graph" else
                      decode(ids[:,step:step+1],cache))
            timeline[step-(length-steps)+1].record()
        timeline[-1].synchronize()
        decode_wall = time.perf_counter()-decode_start
    if cache.length != length or not bool(torch.isfinite(logits).all()):
        raise RuntimeError("decoder failed the sequence length or finite-logit gate")
    step_times = [left.elapsed_time(right) for left, right in zip(timeline, timeline[1:])]
    return dict(prefill_tokens=batch*(length-steps), prefill_seconds=first_forward, ttft_seconds=ttft,
                decode_steps=steps, decode_wall_seconds=decode_wall,
                decode_cuda_timeline_ms=timeline[0].elapsed_time(timeline[-1]),
                decode_step_ms=step_times, decode_step_p50_ms=statistics.median(step_times),
                decode_step_p95_ms=_percentile(step_times,.95), tpot_ms=decode_wall*1000/steps,
                token_per_second=batch*steps/decode_wall, full_wall_seconds=ttft+decode_wall,
                physical_cache_bytes=cache.allocated_bytes, cache_inventory=cache.inventory(),
                effective_backend=decoder.backend, compact_base_path=cache.compact_base_path,
                timing_mode=timing_mode, **graph,
                prefill_memory=prefill_stats, decode_memory=decode_memory.stats())
