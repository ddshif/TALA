"""Contiguous incremental inference for the full-history looped architectures."""
from dataclasses import dataclass, field
from types import MethodType

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from .inference_compact import COMPACT_BACKENDS
from .inference_grouping import COMPACT_GROUP_STRATEGIES, prefix_overlap_order
from .models.components import apply_rope, split_heads


GROUPED_SPLIT_OPTIONS = {
    "triton_precise_query": {"projection": "fp32_query"},
    "triton_precise": {"projection": "fp32_full"},
    "triton_grouped_heads": {"group_heads": 32},
    "triton_precise_grouped_heads": {"projection": "fp32_full", "group_heads": 32},
}
BMM_BACKENDS = {
    "bmm_tensor_core": {},
    "bmm_precise": {"compensated": True},
    "tiled_score_gemm": {"score_tile": 64},
    "tiled_score_gemm_precise": {"score_tile": 64, "compensated": True},
    "bmm_fp32_value_projection": {"full_value_projection": True},
    "bmm_fp32_value": {"full_value_sum": True},
    "bmm_fp32_value_pack_only": {"full_value_sum": True, "fused_probability_parts": True},
    "bmm_fp32_value_pack_prepare": {
        "full_value_sum": True, "fused_probability_parts": True, "fused_score_prepare": True,
    },
    "bmm_fp32_value_pack_score_sum": {
        "full_value_sum": True, "fused_probability_parts": True, "fused_score_prepare": True,
        "fused_score_sum": True,
    },
    "bmm_fp32_value_pack_score_value": {
        "full_value_sum": True, "fused_probability_parts": True, "fused_score_prepare": True,
        "fused_score_sum": True, "fused_value_limb_prep": True,
    },
    "bmm_fp32_value_pack_readout": {
        "full_value_sum": True, "fused_probability_parts": True, "fused_score_prepare": True,
        "fused_score_sum": True, "fused_value_limb_prep": True, "fused_value_readout": True,
    },
    "bmm_fp32_value_packed_av": {
        "full_value_sum": True, "fused_probability_parts": True, "fused_score_prepare": True,
        "fused_score_sum": True, "fused_value_limb_prep": True, "fused_value_readout": True,
        "packed_value_gemm": True,
    },
    "bmm_fp32_packed_q_av": {
        "full_query": True, "full_value_sum": True, "fused_probability_parts": True,
        "fused_score_prepare": True, "fused_score_sum": True, "fused_value_limb_prep": True,
        "fused_value_readout": True, "packed_value_gemm": True, "packed_query_gemm": True,
    },
    "bmm_fp32_packed_q_av_up": {
        "full_query": True, "full_value_sum": True, "fused_probability_parts": True,
        "fused_score_prepare": True, "fused_score_sum": True, "fused_value_limb_prep": True,
        "fused_value_readout": True, "packed_value_gemm": True, "packed_query_gemm": True,
        "packed_value_up": True,
    },
    "bmm_fp32_query": {"full_query": True},
}


_CONTIGUOUS_PREFILL_CANONICAL = "bmm_fp32_tiled_qk_blocked_av_canonical_contiguous_prefill"
BMM_BACKENDS[_CONTIGUOUS_PREFILL_CANONICAL] = {
    "score_tile": 64, "full_query": True, "full_value_sum": True,
    "fused_probability_parts": True, "fused_score_prepare": True,
    "fused_value_limb_prep": True, "fused_value_readout": True, "packed_value_gemm": True,
    "packed_value_up": True, "canonical_blocked": True,
}


def _mixed_linear(module, x):
    return F.linear(x.to(module.weight.dtype), module.weight, module.bias)


def enable_fp32_residual(model, *, fp32_logits=False):
    """Retain BF16 weights and projections with FP32 residual accumulation."""
    if model.training or model.embedding.weight.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 model in eval mode")
    model._fp32_logits = fp32_logits
    if getattr(model, "_fp32_residual", False):
        return model
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = MethodType(_mixed_linear, module)
    model.embedding.register_forward_hook(lambda module, args, output: output.float())
    model.output_norm.register_forward_hook(
        lambda module, args, output: output.to(model.embedding.weight.dtype)
    )
    model._fp32_residual = True
    return model


def project_head(model, hidden):
    normalized = model.output_norm(hidden)
    if getattr(model,"_fp32_logits",False):
        if not normalized.is_cuda or normalized.dtype!=torch.bfloat16:
            raise ValueError("FP32 output projection requires CUDA BF16 input and weights")
        projected = torch.mm(normalized.reshape(-1,normalized.shape[-1]),
                             model.embedding.weight.T,out_dtype=torch.float32)
        return projected.reshape(*normalized.shape[:-1],model.embedding.num_embeddings)
    return F.linear(normalized,model.embedding.weight)


@dataclass
class ContiguousCache:
    """One batch of independent requests with a shared current sequence length."""

    capacity: int
    owner: object = field(repr=False)
    length: int = 0
    storage: dict = field(default_factory=dict)
    batch: int | None = None
    valid: bool = True
    token_base: object = field(default=None, repr=False)
    device_position: Tensor | None = field(default=None, repr=False)
    request_order: Tensor | None = field(default=None, repr=False)
    request_inverse: Tensor | None = field(default=None, repr=False)
    _parent_slice: tuple["ContiguousCache", slice] | None = field(default=None, repr=False)
    compact_base_path: str | None = None
    compact_fallback_reason: str | None = None
    direct_decoder: object | None = field(default=None, repr=False)

    def _new_bank(self, key, tensor, length):
        if self._parent_slice is None:
            return tensor.new_empty((*tensor.shape[:-2], length, tensor.shape[-1]))
        parent, rows = self._parent_slice
        if key not in parent.storage:
            parent.storage[key] = tensor.new_empty((parent.batch, *tensor.shape[1:-2], length, tensor.shape[-1]))
        return parent.storage[key][rows]

    def append(self, key, x):
        if self.device_position is not None:
            bank = self.storage[key]
            bank.index_copy_(-2,self.device_position,x)
            return bank
        # All cache tensors use the penultimate dimension for sequence.
        end = self.length + x.shape[-2]
        if end > self.capacity:
            raise ValueError("cache capacity exceeded")
        if key not in self.storage:
            if self.length:
                raise RuntimeError("attempted to create a history bank after prefill")
            self.storage[key] = self._new_bank(key, x, self.capacity)
        bank = self.storage[key]
        bank[..., self.length:end, :].copy_(x)
        return bank[..., :end, :]

    def history(self, key, end):
        if self.device_position is not None:
            return self.storage[key]
        return self.storage[key][..., :end, :]

    def append_window(self, key, tensor, window):
        end = self.length + tensor.shape[-2]
        keep = min(window, tensor.shape[-2])
        if key not in self.storage:
            if self.length:
                raise RuntimeError("local cache must be created during prefill")
            self.storage[key] = self._new_bank(key, tensor, window)
        bank = self.storage[key]
        slots = torch.arange(end-keep, end, device=tensor.device).remainder(window)
        bank.index_copy_(-2, slots, tensor[..., -keep:, :])
        return bank[..., :min(end, window), :]

    def inventory(self):
        tensors = {str(key): tensor for key, tensor in self.storage.items()}
        if self.token_base is not None:
            tensors.update(self.token_base.tensors())
        if self.device_position is not None:
            tensors["device_position"] = self.device_position
        if self.request_order is not None:
            tensors["request_order"] = self.request_order
            tensors["request_inverse"] = self.request_inverse
        return {str(key): {"shape": list(t.shape), "stride": list(t.stride()),
                           "dtype": str(t.dtype), "bytes": t.untyped_storage().nbytes()}
                for key, t in tensors.items()}

    @property
    def allocated_bytes(self):
        tensors = list(self.storage.values())
        if self.token_base is not None:
            tensors.extend(self.token_base.tensors().values())
        if self.device_position is not None:
            tensors.append(self.device_position)
        if self.request_order is not None:
            tensors.extend((self.request_order, self.request_inverse))
        unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
        return sum(unique.values())

    def reset(self):
        self.length = 0
        self.batch = None
        self.storage.clear()
        self.valid = True
        self.token_base = None
        self.device_position = None
        self.request_order = None
        self.request_inverse = None
        self.compact_base_path = None
        self.compact_fallback_reason = None
        self.direct_decoder = None


def expanded_attention(query, key, value, scale, *, causal=False, legal=None, flash=False):
    """Explicit memory-efficient CUDA dispatch or FP32 reference arithmetic."""
    if flash:
        if legal is not None:
            raise ValueError("flash path requires independent unpadded prompts")
        # PyTorch Flash SDPA requires equal Q/K/V widths. Report padded storage
        # separately if a caller elects to persist the padded tensors.
        width = max(query.shape[-1], value.shape[-1])
        q, k, v = (F.pad(x, (0, width - x.shape[-1])) if x.shape[-1] != width else x
                   for x in (query, key, value))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)[..., :value.shape[-1]]
    score = query.float() @ key.float().transpose(-1, -2) * scale
    if legal is not None:
        score = score.masked_fill(~legal, -torch.inf)
    elif causal:
        score = score.masked_fill(torch.ones_like(score, dtype=torch.bool).triu(1), -torch.inf)
    return (score.softmax(-1) @ value.float()).to(query.dtype)


def _legal_prefix(history, device_position):
    if device_position is None:
        return None
    return (torch.arange(history.shape[-2],device=history.device)<=device_position)[None,None,None,:]


def _read_expanded(query,key,value,scale,cache,*,prefill,flash,efficient=False):
    legal = _legal_prefix(key,cache.device_position)
    if (legal is not None and flash) or efficient:
        mask = None if legal is None else torch.zeros(
            legal.shape,device=query.device,dtype=query.dtype).masked_fill(~legal,-torch.inf)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(query,key,value,attn_mask=mask,scale=scale)
    return expanded_attention(query,key,value,scale,causal=prefill,legal=legal,flash=flash)


def absorbed_attention(query, position, latents, codecs, *, scale, legal=None, return_state=False,
                       packed_weights=None):
    """Apply one softmax over positions and absorb each independent latent pool.

    Uses FP32 arithmetic for the reference. BF16 cache layouts are preserved.
    An optional legality mask has shape [batch, 1, 1, source_length].
    """
    if query.shape[-2] != 1 or len(latents) != len(codecs) or not latents:
        raise ValueError("expected one decode query and paired latent pools/codecs")
    _, heads, _, _ = query.shape
    pos_width = position.shape[-1]
    content = query[..., :-pos_width].squeeze(-2).float()
    pos_query = query[..., -pos_width:].squeeze(-2).float()
    logits = pos_query @ position.squeeze(1).float().transpose(-1, -2)
    value_weights = []
    for index,(latent,codec) in enumerate(zip(latents,codecs,strict=True)):
        if codec.up_k.bias is not None or codec.up_v.bias is not None:
            raise ValueError("this absorbed path requires bias-free up projections")
        if packed_weights is None:
            wk = codec.up_k.weight.reshape(heads,content.shape[-1],latent.shape[-1]).float()
            wv = codec.up_v.weight.reshape_as(wk).float()
        else:
            wk,wv = packed_weights[index]
        absorbed_q = torch.einsum("bhd,hdr->bhr", content, wk)
        logits = logits + absorbed_q @ latent.float().transpose(-1, -2)
        value_weights.append(wv)
    logits = logits * scale
    if legal is not None:
        logits = logits.masked_fill(~legal.squeeze(-2), -torch.inf)
    probabilities = logits.softmax(-1)
    output = sum(torch.einsum("bhr,hdr->bhd", probabilities @ latent.float(), wv)
                 for latent, wv in zip(latents, value_weights))
    if return_state:
        return output.unsqueeze(-2), torch.logsumexp(logits, dim=-1).unsqueeze(-1)
    return output.unsqueeze(-2).to(query.dtype)


def flash_latent_attention(query, packed, codec, *, rank, scale):
    """Use Flash GQA with one physical latent-plus-position head."""
    heads = query.shape[1]
    content_width = codec.up_k.out_features // heads
    content = query[..., :content_width].squeeze(2)
    position = query[..., content_width:].squeeze(2)
    wk = codec.up_k.weight.reshape(heads, content_width, rank)
    wv = codec.up_v.weight.reshape_as(wk)
    transformed = torch.einsum("bhd,hdr->bhr", content, wk)
    q = torch.cat((transformed, position), dim=-1).unsqueeze(2)
    kv = packed.unsqueeze(1)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        value = F.scaled_dot_product_attention(q, kv, kv, scale=scale, enable_gqa=True)
    return torch.einsum("bhr,hdr->bhd", value[:, :, 0, :rank], wv).unsqueeze(2)


class Inference:
    """Use the original projections, recurrence, RoPE, FFN and tied LM head."""

    def __init__(self, model, *, backend="absorbed", flash_prefill=False,
                 compact_group_size=None, prefill_chunk_size=None, prefill_batch_chunk_size=None,
                 compact_parallel_group_limit=None, compact_group_strategy=None,
                 compact_persistent_bank=False, compact_grouped_mma=False,
                 compact_grouped_compensation=None, memory_policy=None):
        from .inference_memory_policy import MemoryPolicy
        self.memory_policy = MemoryPolicy.resolve(memory_policy)
        self.requested_backend = backend
        dense_compact_prefill = backend == "grouped_base_singleton_dense_prefill_tc"
        named_group_size = {"grouped_base_singleton_tc": 1, "grouped_base_contig4_tc": 4}.get(backend)
        if dense_compact_prefill:
            named_group_size = 1
            if prefill_batch_chunk_size not in (None, 4) or prefill_chunk_size not in (None, 1024):
                raise ValueError(f"{backend} uses 4-request prefill and an FFN chunk of 1024")
            prefill_batch_chunk_size = 4
            prefill_chunk_size = 1024
        if named_group_size is not None:
            if (compact_group_size not in (None, named_group_size) or compact_group_strategy is not None or
                compact_grouped_compensation is not None):
                raise ValueError(f"{backend} uses fixed group size {named_group_size} and standard precision")
            # The named paths expose the exact grouped configuration to legacy harnesses.
            if dense_compact_prefill:
                backend = "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_tc"
            else:
                backend = "batch_factored_fused_parallel_bf16_tokenmajor_bucketed_rank_tail_split_groups_tc"
            compact_group_size = named_group_size
            compact_persistent_bank = True
            compact_grouped_mma = True
        self.model = model
        self.config = model.config
        mode = getattr(self.config, "mode", None)
        from .inference_nonloop import MODES
        nonloop = {"gall_mla": "nonloop_tala", "mla": "nonloop_mla", "mla_by_layer": "nonloop_mla"}
        if mode in MODES:
            nonloop[mode] = "nonloop_reference"
        self.architecture = getattr(self.config, "architecture", nonloop.get(mode))
        if (self.architecture == "nonloop_reference") != (backend == "reference_kv"):
            raise ValueError("R=1 controls and ablations require the reference_kv backend")
        if backend == "reference_kv" and flash_prefill:
            raise ValueError("reference_kv does not implement Flash prefill")
        self.recursions = getattr(self.config, "recursions", 1)
        sliding = self.architecture in {"tala_swa", "lpt_mla_swa"}
        if self.architecture not in {"tala", "lt_mla", "lpt_mla", "vanilla_lt", "nonloop_reference",
                                     "nonloop_tala", "nonloop_mla", "tala_swa", "lpt_mla_swa"}:
            raise ValueError(f"unsupported incremental architecture: {self.architecture}")
        if backend not in {"reference_kv", "expanded", "reconstruct", "absorbed", "absorbed_prepacked", "flash_expanded",
                           "efficient_expanded", "triton_absorbed", "triton_fused",
                           "triton_compensated", "triton_batch_split", "token_indexed", "token_hybrid",
                           "flash_latent", "swa_absorbed", "swa_reconstruct", "swa_triton",
                           "swa_compensated"} | GROUPED_SPLIT_OPTIONS.keys() | BMM_BACKENDS.keys() | COMPACT_BACKENDS:
            raise ValueError(f"unsupported incremental backend: {backend}")
        if sliding != backend.startswith("swa_"):
            raise ValueError("global-local models require a global-local inference backend")
        if "_tokenmajor" in backend and self.architecture != "tala":
            raise ValueError("token-major banks currently require full-history looped TALA")
        if self.architecture == "nonloop_tala" and self.config.stage_start_layer != 1:
            raise ValueError("this non-loop cache requires a Stage in every physical layer")
        if self.architecture == "vanilla_lt" and backend not in {"expanded","flash_expanded","efficient_expanded"}:
            raise ValueError("vanilla LT requires a dense KV backend")
        if backend in (GROUPED_SPLIT_OPTIONS.keys() | BMM_BACKENDS.keys()) and self.architecture not in {
            "tala", "lt_mla", "lpt_mla"
        }:
            raise ValueError("this absorbed backend requires a full-history looped latent model")
        if backend in {"token_indexed","token_hybrid"} and (self.architecture not in {"tala", "nonloop_tala"} or
                getattr(self.config, "group_span", self.config.num_layers) < self.config.num_layers):
            raise ValueError("token-indexed Base requires a TALA writer at the first layer only")
        if backend == "flash_latent" and (self.architecture != "lt_mla" or
                                          self.config.latent_width + self.config.position_dim > 256):
            raise ValueError("Flash latent requires LT-MLA with joint head width at most 256")
        if model.training:
            raise ValueError("put the model in eval mode before creating the decoder")
        if prefill_chunk_size is not None and (type(prefill_chunk_size) is not int or prefill_chunk_size <= 0):
            raise ValueError("prefill_chunk_size must be a positive integer")
        if prefill_batch_chunk_size is not None:
            if type(prefill_batch_chunk_size) is not int or prefill_batch_chunk_size <= 0:
                raise ValueError("prefill_batch_chunk_size must be a positive integer")
            if backend in {"token_indexed", "token_hybrid"}:
                raise ValueError("legacy token dictionary caches do not support batch-chunked prefill")
        self.backend = backend
        self.flash_prefill = flash_prefill or backend in {"flash_expanded", "efficient_expanded"}
        self.prefill_chunk_size = prefill_chunk_size
        self.prefill_batch_chunk_size = prefill_batch_chunk_size
        self._dense_compact_prefill = dense_compact_prefill
        self.owner = object()
        self.projection_weights = {}
        self.base_dictionary = None
        self._dictionary_signature = None
        if compact_group_strategy is not None:
            if compact_group_strategy not in COMPACT_GROUP_STRATEGIES:
                raise ValueError("unsupported compact request group strategy")
            if backend not in COMPACT_BACKENDS or "_parallel" not in backend:
                raise ValueError("compact group strategies require a parallel compact backend")
            if compact_group_size is not None:
                raise ValueError("choose a compact group strategy or explicit group size")
            compact_group_size = 1 if compact_group_strategy == "SINGLETON" else 4
        self.compact_group_strategy = compact_group_strategy
        self.compact_group_size = compact_group_size
        self.compact_parallel_group_limit = compact_parallel_group_limit
        if type(compact_persistent_bank) is not bool or (compact_persistent_bank and (
            self.architecture != "tala" or backend not in COMPACT_BACKENDS or "_parallel" not in backend
        )):
            raise ValueError("persistent active Base storage requires a parallel compact TALA backend")
        self.compact_persistent_bank = compact_persistent_bank
        if type(compact_grouped_mma) is not bool or (compact_grouped_mma and (
            not compact_persistent_bank or "_fused" not in backend
        )):
            raise ValueError("heterogeneous Base MMA requires persistent bank and fused Stage")
        self.compact_grouped_mma = compact_grouped_mma
        if compact_grouped_compensation is not None and (
            not compact_grouped_mma or compact_grouped_compensation not in ("score", "value", "both")
        ):
            raise ValueError("choose score, value or both compensation for heterogeneous Base MMA")
        self.compact_grouped_compensation = compact_grouped_compensation
        self.compact_additional_compensation = {
            "batch_factored_fused_parallel_bf16_stage_tc": "stage",
            "batch_factored_fused_parallel_bf16_stage_detmass_tc": "stage",
            "batch_factored_fused_parallel_bf16_stage_tokenmajor_tc": "stage",
            "batch_factored_fused_parallel_bf16_stage_tokenmajor_bucketed_tc": "stage",
            "batch_factored_fused_parallel_bf16_stage_tokenmajor_bucketed_rank_tail_tc": "stage",
            "batch_factored_fused_parallel_bf16_output_tc": "output",
        }.get(backend)
        if compact_parallel_group_limit is not None and (
            "_parallel" not in backend or type(compact_parallel_group_limit) is not int
            or compact_parallel_group_limit < 1
        ):
            raise ValueError("a parallel group limit requires a parallel compact backend and positive integer")
        if self.backend in COMPACT_BACKENDS:
            from .inference_compact import base_writer
            base_writer(self.model, self.architecture)
            if compact_group_size is not None and compact_group_size < 1:
                raise ValueError("compact group size must be positive")
        elif compact_group_size is not None:
            raise ValueError("compact group size requires a compact Base backend")

    @torch.inference_mode()
    def prepare_compact_dictionary(self):
        """Build the shared table before warm request timing."""
        from .inference_compact import base_writer, build_dictionary, writer_signature
        if self.backend not in COMPACT_BACKENDS:
            raise ValueError("the decoder does not use a compact Base dictionary")
        writer, norm = base_writer(self.model, self.architecture)
        signature = writer_signature(self.model, writer, norm)
        if self.base_dictionary is None:
            self.base_dictionary = build_dictionary(self.model, self.architecture)
            self._dictionary_signature = signature
        elif self._dictionary_signature != signature:
            raise ValueError("Base writer changed; recreate the decoder and invalidate every request cache")
        if self.static_dictionary_bytes > self.memory_policy.fixed_extra_cap_bytes:
            raise ValueError("FIXED_POLICY_LIMIT: Base dictionary exceeds fixed resource budget")
        return self.base_dictionary

    @property
    def static_dictionary_bytes(self):
        return 0 if self.base_dictionary is None else self.base_dictionary.untyped_storage().nbytes()

    def _absorption_weights(self,codecs):
        if self.backend not in {"absorbed_prepacked", "triton_compensated", "swa_compensated"}:
            return None
        cfg = self.config
        out=[]
        for codec in codecs:
            key=id(codec)
            if key not in self.projection_weights:
                self.projection_weights[key] = tuple(
                    op.weight.reshape(cfg.num_heads,cfg.head_dim,-1).float()
                    for op in (codec.up_k,codec.up_v)
                )
            out.append(self.projection_weights[key])
        return out

    @property
    def static_projection_bytes(self):
        model_storage={p.untyped_storage().data_ptr() for p in self.model.parameters()}
        unique={value.untyped_storage().data_ptr():value.untyped_storage().nbytes()
                for pair in self.projection_weights.values() for value in pair
                if value.untyped_storage().data_ptr() not in model_storage}
        return sum(unique.values())

    def _expanded(self, latents, codecs, position):
        pairs = [codec.decode(latent) if hasattr(codec, "decode") else
                 (split_heads(codec.up_k(latent), self.config.num_heads, self.config.head_dim),
                  split_heads(codec.up_v(latent), self.config.num_heads, self.config.head_dim))
                 for latent, codec in zip(latents, codecs)]
        keys = sum(pair[0] for pair in pairs)
        values = sum(pair[1] for pair in pairs)
        return torch.cat((keys, position.expand(-1, keys.shape[1], -1, -1)), dim=-1), values

    def _reader(self, attention, hidden, cos, sin, cache, current, layer, recursion, prefill):
        cfg = self.config
        if self.architecture in {"tala_swa", "lpt_mla_swa"}:
            from .inference_swa import reader
            return reader(self, attention, hidden, cos, sin, cache, current, layer, recursion, prefill)
        if self.architecture == "nonloop_reference":
            from .inference_nonloop import reader
            return reader(attention, hidden, cos, sin, cache, current, layer, prefill)
        if self.architecture in {"nonloop_tala", "nonloop_mla"}:
            return self._nonloop_reader(attention, hidden, cos, sin, cache, current, layer, prefill)
        q = attention._query(hidden, cos, sin)
        end = cache.length + q.shape[-2]
        scale = (cfg.head_dim + cfg.position_dim) ** -0.5
        latent_sources, codecs = [], []
        expanded = self.backend in {"expanded", "flash_expanded", "efficient_expanded"}
        token_indexed = self.backend in {"token_indexed","token_hybrid"}
        token_hybrid = self.backend == "token_hybrid"
        flash_latent = self.backend == "flash_latent"
        compact = self.backend in COMPACT_BACKENDS
        flash = self.flash_prefill if prefill else self.backend == "flash_expanded"
        efficient = not prefill and self.backend == "efficient_expanded"

        if expanded and self.architecture == "lpt_mla" and recursion > 1:
            key = cache.history((layer, 1, "key"), end)
            value = cache.history((layer, 1, "value"), end)
            return _read_expanded(q,key,value,scale,cache,prefill=prefill,flash=flash,
                                  efficient=efficient)[..., :cfg.head_dim]

        def publish(key, x):
            if expanded:
                current[key] = x
                return x
            return cache.append(key, x)

        def read(key):
            return current[key] if expanded else cache.history(key, end)

        position_rec = recursion if self.architecture == "lt_mla" else 1
        position_key = (layer, position_rec, "position")
        # The positional writer is evaluated once per native positional bank.
        if recursion == position_rec:
            pos = apply_rope(attention.position_k(hidden).unsqueeze(1),
                             cos.to(hidden.dtype), sin.to(hidden.dtype))
            pos = pos.to(q.dtype)
            position = pos if flash_latent else publish(position_key, pos)
        else:
            position = read(position_key)

        if self.architecture == "vanilla_lt":
            key, value = attention.dense.write(hidden)
            key = torch.cat((key, position[..., -q.shape[-2]:, :].expand(-1, cfg.num_heads, -1, -1)), dim=-1)
        else:
            if self.architecture == "tala":
                owner = layer - layer % cfg.group_span
                base_key = (owner, 1, "base")
                base = attention.banks["1"]
                if not compact and layer == owner and recursion == 1:
                    row = base.write(hidden)
                    if token_indexed:
                        if prefill:
                            from .inference_token_index import TokenIndexedBase
                            cache.token_base = TokenIndexedBase(
                                current["token_ids"], row, capacity=cache.capacity,
                                vocab_size=cfg.vocab_size)
                            current[base_key] = row
                        else:
                            current["base_update"] = cache.token_base.append(
                                current["token_ids"],row,cache.length)
                    else:
                        publish(base_key, row)
                stage = attention._stage_bank(recursion)
                if stage is not None:
                    stage_key = (layer, recursion, "stage")
                    publish(stage_key, stage.write(hidden))
                    latent_sources.append(stage_key)
                    codecs.append(stage)
                latent_sources.insert(0, base_key)
                codecs.insert(0, base)
                if compact and not prefill:
                    from .inference_compact import compact_factored_attention
                    stage_history = read(latent_sources[1]) if stage is not None else None
                    return compact_factored_attention(
                        q, position, self.base_dictionary, cache.token_base, stage_history, codecs,
                        scale=scale, segmented=self.backend == "segmented_factored",
                        fused=self.backend.startswith("batch_factored_fused"),
                        tensor_core_project=self.backend.endswith("_tc"),
                        tile_tokens=64 if "_tile64" in self.backend else 32,
                        compensated="_bf16" not in self.backend,
                        additional_compensation=self.compact_additional_compensation,
                        device_position=cache.device_position,
                        active_tables=current.get("compact_step_tables"),
                        parallel_tables=current.get("compact_parallel_tables"),
                        split_features="_rank_tail_" in self.backend,
                        split_groups="_split_groups_" in self.backend,
                        grouped_compensation=self.compact_grouped_compensation,
                    )
                if token_indexed:
                    if token_hybrid and recursion==1:
                        cache.token_base.cache_decoded(layer,base,current.get("base_update"))
                    if not prefill:
                        from .inference_token_index import token_indexed_attention
                        stages = [read(key) for key in latent_sources[1:]]
                        return token_indexed_attention(q, position, cache.token_base, stages,
                                                       codecs, scale=scale,layer=layer if token_hybrid else None)
            else:
                lt = self.architecture == "lt_mla"
                latent_key = (layer, recursion if lt else 1, "content")
                bank = (attention.codecs[recursion-1] if lt and not cfg.tied_memory else
                        attention.banks["shared" if lt else "1"])
                if lt or recursion == 1:
                    if hasattr(bank, "write"):
                        latent = bank.write(hidden)
                    else:
                        x = bank.down(hidden)
                        y = x.float()
                        latent = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) +
                                                  cfg.rms_norm_eps)).to(x.dtype) * attention.content_norm
                    if flash_latent:
                        packed = cache.append(latent_key, torch.cat((latent, position[:, 0]), dim=-1))
                        if not prefill:
                            return flash_latent_attention(q, packed, bank,
                                                          rank=cfg.latent_width, scale=scale)
                        latent = packed[..., :cfg.latent_width]
                        key, value = self._expanded([latent], [bank], position)
                        return expanded_attention(q, key, value, scale, causal=True,
                                                  flash=flash)[..., :cfg.head_dim]
                    publish(latent_key, latent)
                latent_sources.append(latent_key)
                codecs.append(bank)
            if compact:
                latents = [current["compact_prefill_base"]] + [read(k) for k in latent_sources[1:]]
            elif token_indexed:
                latents = [current[base_key]] + [read(k) for k in latent_sources[1:]]
            else:
                latents = [read(k) for k in latent_sources]
            if not prefill and self.backend in {"absorbed","absorbed_prepacked"}:
                return absorbed_attention(q,position,latents,codecs,scale=scale,
                                          legal=_legal_prefix(position,cache.device_position),
                                          packed_weights=self._absorption_weights(codecs))
            if not prefill and self.backend in BMM_BACKENDS:
                from .inference_bmm import bmm_absorbed
                options = dict(BMM_BACKENDS[self.backend], workspace_limit_bytes=self.memory_policy.decode_workspace_cap_bytes)
                if options.get("fused_score_prepare"):
                    return bmm_absorbed(q, position, latents, codecs, scale=scale,
                                        device_position=cache.device_position, **options)
                return bmm_absorbed(q, position, latents, codecs, scale=scale,
                                    legal=_legal_prefix(position, cache.device_position),
                                    **options)
            if not prefill and self.backend in {"triton_absorbed", "triton_fused"}:
                from .inference_triton import triton_absorbed
                return triton_absorbed(q, position, latents, codecs, scale=scale,
                                       fused_merge=self.backend == "triton_fused",
                                       device_position=cache.device_position)
            if not prefill and self.backend in (
                {"triton_compensated", "triton_batch_split"} | GROUPED_SPLIT_OPTIONS.keys()
            ):
                from .inference_triton_grouped import triton_absorbed
                return triton_absorbed(
                    q, position, latents, codecs, scale=scale, fused_merge=True,
                    device_position=cache.device_position,
                    compensated=self.backend == "triton_compensated",
                    bound_split_workspace=True, workspace_limit_bytes=self.memory_policy.decode_workspace_cap_bytes,
                    **GROUPED_SPLIT_OPTIONS.get(self.backend, {}),
                )
            if prefill and self.backend == _CONTIGUOUS_PREFILL_CANONICAL:
                # Native uses dense latent rows for projection. Match its
                # geometry per Reader without retaining expanded history.
                latents = [latent.contiguous() for latent in latents]
                position = position.contiguous()
            elif prefill and self._dense_compact_prefill:
                # Base is already a dense dictionary gather. Match the original
                # projection layout for one Reader's padded Stage and Pos views.
                latents = [latents[0], *(stage.contiguous() for stage in latents[1:])]
                position = position.contiguous()
            key, value = self._expanded(latents, codecs, position)

        key, value = key.to(q.dtype), value.to(q.dtype)
        if expanded:
            bank_rec = 1 if self.architecture == "lpt_mla" else recursion
            key_id, value_id = (layer, bank_rec, "key"), (layer, bank_rec, "value")
            if self.backend == "flash_expanded":
                value = F.pad(value, (0, key.shape[-1] - value.shape[-1]))
            if recursion == bank_rec:
                key, value = cache.append(key_id, key), cache.append(value_id, value)
            else:
                key, value = cache.history(key_id, end), cache.history(value_id, end)
        heads = _read_expanded(q,key,value,scale,cache,prefill=prefill,flash=flash,efficient=efficient)
        return heads[..., :cfg.head_dim]

    def _nonloop_reader(self, attention, hidden, cos, sin, cache, current, layer, prefill):
        cfg = self.config
        heads = cfg.num_heads
        proj = attention.q_proj(hidden).reshape(*hidden.shape[:2], heads, -1).transpose(1, 2)
        content, positional = proj.split((cfg.head_dim,cfg.position_dim),dim=-1)
        q = torch.cat((content,apply_rope(positional,cos.to(proj.dtype),sin.to(proj.dtype))),dim=-1)
        position = apply_rope(attention.position_k(hidden).unsqueeze(1),
                              cos.to(hidden.dtype),sin.to(hidden.dtype)).to(q.dtype)
        scale = (cfg.head_dim+cfg.position_dim)**-.5
        expanded = self.backend in {"expanded","flash_expanded","efficient_expanded"}
        flash = self.flash_prefill if prefill else self.backend=="flash_expanded"
        if not expanded:
            position = cache.append((layer,1,"position"),position)
        if self.architecture=="nonloop_tala":
            base = attention.base_decoder
            stage = attention.stage
            codecs = [base,stage]
            value = stage.write(hidden)
            if not expanded:
                value = cache.append((layer,1,"stage"),value)
            if self.backend in COMPACT_BACKENDS:
                if not prefill:
                    from .inference_compact import compact_factored_attention
                    return compact_factored_attention(
                        q, position, self.base_dictionary, cache.token_base, value, codecs,
                        scale=scale, segmented=self.backend == "segmented_factored",
                        fused=self.backend.startswith("batch_factored_fused"),
                        tensor_core_project=self.backend.endswith("_tc"),
                        tile_tokens=64 if "_tile64" in self.backend else 32,
                        compensated="_bf16" not in self.backend,
                        additional_compensation=self.compact_additional_compensation,
                        device_position=cache.device_position,
                        active_tables=current.get("compact_step_tables"),
                        parallel_tables=current.get("compact_parallel_tables"),
                        split_features="_rank_tail_" in self.backend,
                        split_groups="_split_groups_" in self.backend,
                        grouped_compensation=self.compact_grouped_compensation,
                    )
            if self.backend=="token_hybrid":
                cache.token_base.cache_decoded(layer,base,current.get("base_update"))
            if self.backend in {"token_indexed","token_hybrid"} and not prefill:
                from .inference_token_index import token_indexed_attention
                return token_indexed_attention(q,position,cache.token_base,[value],codecs,scale=scale,
                                               layer=layer if self.backend=="token_hybrid" else None)
            latents = [current.get("compact_prefill_base", current.get("base")),value]
        else:
            codec = attention.mla
            value = codec.write(hidden)
            if not expanded:
                value = cache.append((layer,1,"content"),value)
            latents, codecs = [value], [codec]
        if not prefill and self.backend in {"absorbed","absorbed_prepacked"}:
            return absorbed_attention(q,position,latents,codecs,scale=scale,
                                      legal=_legal_prefix(position,cache.device_position),
                                      packed_weights=self._absorption_weights(codecs))
        if not prefill and self.backend in {"triton_absorbed","triton_fused"}:
            from .inference_triton import triton_absorbed
            return triton_absorbed(q,position,latents,codecs,scale=scale,
                                  fused_merge=self.backend=="triton_fused",
                                  device_position=cache.device_position)
        key,value = self._expanded(latents,codecs,position)
        if expanded:
            if flash:
                value = F.pad(value,(0,key.shape[-1]-value.shape[-1]))
            key = cache.append((layer,1,"key"),key)
            value = cache.append((layer,1,"value"),value)
        return _read_expanded(q,key,value,scale,cache,prefill=prefill,flash=flash,
                              efficient=not prefill and self.backend=="efficient_expanded")[...,:cfg.head_dim]

    def _execute(self, ids, cache):
        prefill = cache.length == 0
        end = cache.length + ids.shape[-1]
        if end > cache.capacity or end > self.config.context_length:
            raise ValueError("sequence exceeds declared context/cache capacity")
        if self.model.training or cache.owner is not self.owner or not cache.valid:
            raise ValueError("decoder requires eval mode and a valid cache from this instance")
        if cache.direct_decoder is not None and cache.direct_decoder is not self:
            return cache.direct_decoder._execute(ids, cache)
        if ids.ndim != 2 or ids.dtype != torch.long or min(ids.shape) <= 0 or ids.device != self.model.embedding.weight.device:
            raise ValueError("expected nonempty int64 [batch, length] on model device")
        if ids.device.type == "cpu" and (ids.min() < 0 or ids.max() >= self.config.vocab_size):
            raise ValueError("token ID outside model vocabulary")
        if not prefill and cache.request_order is not None:
            ids = ids.index_select(0, cache.request_order)
        cache.batch = ids.shape[0]
        positions = (torch.arange(cache.length,end,device=ids.device) if cache.device_position is None
                     else cache.device_position)[None]
        hidden = self.model.embedding(ids)
        # The default positions are bounded on the host above. Reuse the model
        # frequencies without RotaryEmbedding.forward's per-token GPU .item().
        angles = positions.float().unsqueeze(-1) * self.model.rotary.inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().to(hidden.dtype)[:, None], angles.sin().to(hidden.dtype)[:, None]
        cache.valid = False
        token_indexed = self.backend in {"token_indexed","token_hybrid"}
        current = {"token_ids": ids} if token_indexed else {}
        if self.backend in COMPACT_BACKENDS:
            from .inference_compact import (
                CompactTokenIndex, compact_parallel_tables, compact_step_tables, persistent_parallel_tables,
            )
            table = self.prepare_compact_dictionary()
            if prefill:
                group_size = self.compact_group_size or (4 if self.backend.startswith("batch_factored") else 1)
                cache.token_base = CompactTokenIndex(
                    ids, capacity=cache.capacity, vocab_size=table.shape[0],
                    group_size=min(group_size, cache.batch),
                    deterministic_mass="_detmass" in self.backend,
                    token_major_prefix="_tokenmajor" in self.backend,
                    frequency_buckets="_bucketed" in self.backend,
                )
                cache.token_base.memory_policy = self.memory_policy
                # The prefill path still emits native expanded K/V. This base
                # gather lives only for one prefill forward and never in KV.
                current["compact_prefill_base"] = table.index_select(0, ids.flatten()).view(
                    *ids.shape, table.shape[-1]
                )
            else:
                index = cache.length if cache.device_position is None else cache.device_position
                persistent = cache.token_base.parallel_tables is not None
                cache.token_base.append(ids, index, table if persistent else None)
                if "_reuse" in self.backend or "_parallel" in self.backend:
                    stage_width = (max(self.config.stage_widths) if self.architecture == "tala"
                                   else self.config.stage_rank)
                    common = dict(heads=self.config.num_heads, stage_width=stage_width,
                                  length=end if cache.device_position is None else cache.capacity)
                    if persistent:
                        current["compact_parallel_tables"] = persistent_parallel_tables(cache.token_base, common["length"])
                    elif "_parallel" in self.backend:
                        reorder_scratch = 0 if cache.request_order is None else cache.batch * (
                            ids.element_size() + self.config.hidden_size * max(4, hidden.element_size())
                        )
                        packed, _ = compact_parallel_tables(table, cache.token_base,
                            group_limit=self.compact_parallel_group_limit,
                            split_groups="_split_groups_" in self.backend,
                            workspace_reserve=reorder_scratch, **common)
                        current["compact_parallel_tables"] = packed
                    else:
                        current["compact_step_tables"] = compact_step_tables(table, cache.token_base, **common)
        elif self.architecture == "nonloop_reference":
            from .inference_nonloop import prepare
            current = prepare(self.model, hidden, ids, cache)
        elif self.architecture == "nonloop_tala":
            base = self.model.base_writer.write(hidden)
            if token_indexed:
                if prefill:
                    from .inference_token_index import TokenIndexedBase
                    cache.token_base = TokenIndexedBase(ids,base,capacity=cache.capacity,
                                                        vocab_size=self.config.vocab_size)
                    current["base"] = base
                else:
                    current["base_update"] = cache.token_base.append(ids,base,cache.length)
            elif self.backend in {"expanded","flash_expanded","efficient_expanded"}:
                current["base"] = base
            else:
                current["base"] = cache.append((0,1,"base"),base)
        for recursion in range(1, self.recursions + 1):
            entry = hidden
            for index, block in enumerate(self.model.layers):
                norm = block.attn_in_norm(hidden)
                heads = self._reader(block.attention, norm, cos, sin, cache, current, index, recursion, prefill)
                attended = heads.transpose(1, 2).reshape(*hidden.shape)
                hidden = hidden + block.o_proj(attended)
                chunk = self.prefill_chunk_size
                if prefill and chunk is not None and hidden.shape[1] > chunk:
                    # The attention residual owns fresh storage, distinct from
                    # the recurrence entry retained for update normalization.
                    for tile in hidden.split(chunk, dim=1):
                        tile.add_(block.mlp(block.mlp_in_norm(tile)))
                else:
                    hidden = hidden + block.mlp(block.mlp_in_norm(hidden))
                if (getattr(self.config, "mode", None) == "yoco_swa"
                        and index + 1 == self.config.self_layers):
                    kv = self.model._global_yoco_kv(hidden, cos, sin)
                    current["global"] = tuple(cache.append(("global", k), x)
                                              for k, x in zip(("k", "v"), kv))
            if recursion < self.recursions:
                hidden = entry + self.model.update_norm(hidden - entry)
        last_hidden = hidden[:, -1]
        if not prefill and cache.request_inverse is not None:
            last_hidden = last_hidden.index_select(0, cache.request_inverse)
        logits = project_head(self.model, last_hidden)
        if prefill and "_tokenmajor" in self.backend:
            cache.token_base.reorder_prefix_banks(cache.storage)
        cache.length = end
        cache.valid = True
        return logits

    def _prefill_direct_fallback(self, ids, capacity, reason):
        if self.memory_policy.strict_requested_backend:
            raise ValueError(f"PATH_MISMATCH: requested {self.requested_backend}; direct fallback refused: {reason}")
        backend = "absorbed"
        if ids.is_cuda and self.model.embedding.weight.dtype == torch.bfloat16:
            backend = "bmm_tensor_core" if self.config.base_width <= 704 else "bmm_fp32_value"
        decoder = Inference(self.model, backend=backend, flash_prefill=self.flash_prefill,
                            prefill_chunk_size=self.prefill_chunk_size,
                            prefill_batch_chunk_size=self.prefill_batch_chunk_size,
                            memory_policy=self.memory_policy)
        # A delegated direct cache belongs only to this parent request API.
        decoder.owner = self.owner
        logits, cache = decoder.prefill(ids, capacity=capacity)
        cache.direct_decoder = decoder
        cache.compact_base_path = "direct"
        cache.compact_fallback_reason = reason
        return logits, cache

    def _finish_prefill(self, logits, cache, original_ids):
        if self.compact_persistent_bank:
            from .inference_compact import CompactBankBudgetError, prepare_parallel_bank

            table = self.base_dictionary
            index = cache.token_base
            index.memory_policy = self.memory_policy
            reordered = cache.request_order is not None
            metadata = list(index.tensors().values())
            if reordered:
                metadata.extend((cache.request_order, cache.request_inverse))
            storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in metadata}
            metadata_bytes = sum(storages.values()) + original_ids.element_size()
            base_limit = cache.batch * cache.capacity * table.shape[1] * table.element_size()
            gather_fits = metadata_bytes <= base_limit
            reason = "compact index exceeds the positional Base allowance"
            if gather_fits:
                workspace_reserve = cache.batch * (original_ids.element_size() + self.config.hidden_size * 4) if reordered else 0
                try:
                    prepare_parallel_bank(table, index, heads=self.config.num_heads, capacity=cache.capacity,
                                          stage_width=max(self.config.stage_widths),
                                          group_limit=self.compact_parallel_group_limit,
                                          split_groups="_split_groups_" in self.backend,
                                          workspace_reserve=workspace_reserve,
                                          dynamic_reserve_per_row=16 if reordered else 0,
                                          heterogeneous=self.compact_grouped_mma,
                                          dynamic_reserve_bytes=original_ids.element_size())
                except CompactBankBudgetError as error:
                    gather_fits = error.gather_fits
                    reason = str(error)
                else:
                    cache.compact_base_path = "active_bank"
            if cache.compact_base_path is None:
                if self.memory_policy.strict_requested_backend:
                    raise ValueError(f"PATH_MISMATCH: active_bank required: {reason}")
                if not gather_fits:
                    capacity = cache.capacity
                    cache.reset()
                    del logits,metadata,storages,index
                    return self._prefill_direct_fallback(original_ids, capacity, reason)
                cache.compact_base_path = "per_step_gather"
                cache.compact_fallback_reason = reason
        if cache.request_inverse is not None:
            logits = logits.index_select(0, cache.request_inverse)
        return logits, cache

    @torch.inference_mode()
    def prefill(self, ids, *, capacity=None):
        """Build causal caches with optional FFN tiling and request subbatching."""
        capacity = self.config.context_length if capacity is None else capacity
        if not 0 < capacity <= self.config.context_length:
            raise ValueError("requested capacity exceeds the model's declared context")
        if self.compact_persistent_bank and ids.ndim == 2 and ids.shape[0]:
            group_size = self.compact_group_size or 4
            group_count = (ids.shape[0] + group_size - 1) // group_size
            minimum_metadata = group_count * self.config.vocab_size * 4
            base_limit = ids.shape[0] * capacity * self.config.base_width * self.model.embedding.weight.element_size()
            if minimum_metadata >= base_limit:
                return self._prefill_direct_fallback(ids, capacity, "vocabulary lookup exceeds positional Base allowance")
        original_ids = ids
        cache = ContiguousCache(capacity, self.owner)
        if (self.compact_group_strategy == "OVERLAP4" and ids.ndim == 2 and ids.shape[0] > 4
                and ids.dtype == torch.long and 0 < ids.shape[1] <= capacity
                and ids.device == self.model.embedding.weight.device):
            order = prefix_overlap_order(ids.cpu().tolist())
            if order != list(range(len(order))):
                cache.request_order = torch.as_tensor(order, dtype=torch.long, device=ids.device)
                cache.request_inverse = cache.request_order.argsort()
                ids = ids.index_select(0, cache.request_order)
        chunk = self.prefill_batch_chunk_size
        if chunk is None or ids.ndim != 2 or ids.shape[0] <= chunk:
            logits = self._execute(ids, cache)
            return self._finish_prefill(logits, cache, original_ids)
        if self.backend in COMPACT_BACKENDS:
            group = self.compact_group_size or (4 if self.backend.startswith("batch_factored") else 1)
            if chunk % group:
                raise ValueError("prefill batch chunk size must be a multiple of the compact group size")
        cache.batch = ids.shape[0]
        logits = []
        for start in range(0, cache.batch, chunk):
            rows = slice(start, min(start + chunk, cache.batch))
            part = ContiguousCache(capacity, self.owner, _parent_slice=(cache, rows))
            logits.append(self._execute(ids[rows], part))
            if part.token_base is None:
                continue
            if cache.token_base is None:
                cache.token_base = part.token_base
                continue
            for group in part.token_base.groups:
                group.batch_start += start
                group.batch_end += start
                cache.token_base.groups.append(group)
        cache.length = ids.shape[-1]
        if cache.token_base is not None and "_detmass" in self.backend:
            cache.token_base.share_mass_positions()
        del part
        return self._finish_prefill(torch.cat(logits), cache, original_ids)

    @torch.inference_mode()
    def decode(self, next_ids, cache):
        if cache.device_position is not None:
            raise ValueError("call the captured decoder for a graph-managed cache")
        if next_ids.ndim != 2 or next_ids.shape != (cache.batch, 1) or not cache.length:
            raise ValueError("decode requires one new token per request and an active cache")
        return self._execute(next_ids, cache)

    @torch.inference_mode()
    def generate(self, ids, *, steps):
        """Greedy fixed-step continuation, returning only newly generated IDs."""
        if steps < 0 or ids.shape[-1] + steps > self.config.context_length:
            raise ValueError("generation outside declared context")
        if steps == 0:
            return ids[:, :0]
        logits, cache = self.prefill(ids, capacity=ids.shape[-1]+steps)
        generated = []
        for step in range(steps):
            next_ids = logits.argmax(-1, keepdim=True)
            generated.append(next_ids)
            if step+1 < steps:
                logits = self.decode(next_ids, cache)
        return torch.cat(generated, dim=-1)
