"""Static-shape CUDA inference, with optional graph capture."""

import torch

from .inference import BMM_BACKENDS, GROUPED_SPLIT_OPTIONS
from .inference_compact import COMPACT_BACKENDS


class StaticDecode:
    """Use the same physical history and device mask as graph replay without capture."""

    @torch.inference_mode()
    def __init__(self, decoder, cache, example_token):
        if cache.owner is not decoder.owner:
            raise ValueError("static decode requires a fresh active cache with room to decode")
        decoder = cache.direct_decoder or decoder
        graph_backends = {"triton_fused", "triton_absorbed", "absorbed", "absorbed_prepacked", "flash_expanded"}
        graph_backends |= GROUPED_SPLIT_OPTIONS.keys() | BMM_BACKENDS.keys() | COMPACT_BACKENDS
        if decoder.backend not in graph_backends or not example_token.is_cuda:
            raise ValueError("static decode requires a supported CUDA cache backend")
        if (not 0 < cache.length < cache.capacity or cache.device_position is not None
                or cache.owner is not decoder.owner or not cache.valid or decoder.model.training
                or example_token.shape != (cache.batch, 1) or example_token.dtype != torch.long):
            raise ValueError("static decode requires a fresh active cache with room to decode")
        self.decoder = decoder
        self.cache = cache
        self.ids = example_token.clone()
        self._stream = torch.cuda.current_stream(example_token.device)
        self._stream_switch = None
        self._length = cache.length
        if decoder.backend == "flash_expanded" and cache.capacity % 8:
            raise ValueError("static Flash-expanded capacity must be divisible by eight")

        initial = cache.length
        metadata = []
        if decoder.backend in COMPACT_BACKENDS:
            metadata = cache.token_base.capture_checkpoint()
        self._position = torch.tensor([initial], dtype=torch.long, device=example_token.device)
        cache.device_position = self._position
        try:
            for tensor in cache.storage.values():
                tensor[..., initial:, :].zero_()
            # Initialize kernel/library state outside the captured step.
            decoder._execute(self.ids, cache)
            self._restore(initial, metadata)
            self._prepare_step()
            self._restore(initial, metadata)
        except BaseException:
            self._restore(initial, metadata)
            cache.device_position = None
            raise

    def _restore(self, length, metadata):
        cache = self.cache
        cache.length = length
        cache.valid = True
        self._position.fill_(length)
        for tensor, saved in metadata:
            tensor.copy_(saved)
        # The warm-up/capture touched only the first unused history slot.
        for tensor in cache.storage.values():
            tensor[..., length:length+1, :].zero_()

    def _prepare_step(self):
        pass

    def _step(self):
        logits = self.decoder._execute(self.ids, self.cache)
        self._position.add_(1)
        return logits

    def _validate_and_copy(self, next_token):
        cache = self.cache
        if (cache.device_position is not self._position or cache.length != self._length
                or cache.length >= cache.capacity or not cache.valid or cache.owner is not self.decoder.owner):
            raise ValueError("static cache was reset, mutated, or is full")
        if (next_token.shape != self.ids.shape or next_token.device != self.ids.device
                or next_token.dtype != self.ids.dtype or self.decoder.model.training):
            raise ValueError("static decode requires the same batch, device, and dtype in eval mode")
        stream = torch.cuda.current_stream(self.ids.device)
        if stream != self._stream:
            if self._stream_switch is None:
                self._stream_switch = torch.cuda.Event()
            self._stream.record_event(self._stream_switch)
            stream.wait_event(self._stream_switch)
            self._stream = stream
        self.ids.copy_(next_token)

    @torch.inference_mode()
    def decode(self, next_token):
        """Execute one full fixed-shape step without capture."""
        self._validate_and_copy(next_token)
        result = self._step()
        self._length += 1
        return result


class CapturedDecode(StaticDecode):
    """Replay a fixed-shape step with current token IDs and a live device cursor."""

    def _prepare_step(self):
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._step()

    @torch.inference_mode()
    def decode(self, next_token):
        """Replay one step. Copy returned logits before another replay to retain them."""
        self._validate_and_copy(next_token)
        self.graph.replay()
        self.cache.length += 1
        self._length += 1
        return self.logits
