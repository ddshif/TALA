"""Reference one-document KV caches for the R=1 controls and ablations.

Reuse the training modules for projected states. Extra ablations that mix
token-specific and contextual K/V keep the decoded content. Their allocation
must be read from cache.inventory(), independently of paper latent budgets.
"""
from __future__ import annotations

import torch
from .models.variants.strong_kv import _local_legal
from .models.variants.nonloop import NonLoopConfig, VERIFIED_MODES
from .models.variants.strong_kv import VERIFIED_STRONG_KV_MODES

MODES = (VERIFIED_MODES | VERIFIED_STRONG_KV_MODES) - {"gall_mla", "mla", "mla_by_layer"}


def prepare(model, hidden, ids, cache):
    cfg = model.config
    if not isinstance(cfg, NonLoopConfig):
        return {}
    context = ids
    if cfg.mode == "local_base_mla":
        # At most three previous tokens enter any of the native local writers.
        if cache.length:
            hist = cache.storage["recent_ids"].squeeze(-1)
            start = max(0, cache.length - 3)
            offsets = torch.arange(start, cache.length, device=ids.device) % 3
            context = torch.cat((hist.index_select(1, offsets), ids), dim=1)
        cache.append_window("recent_ids", ids.unsqueeze(-1), 3)
    embedding = model.embedding(context) if context is not ids else hidden
    base = model._base(embedding, context, torch.zeros_like(context))
    if cfg.mode == "local_base_mla":
        base = base[:, -ids.shape[1]:]
    return dict(ids=ids, embedding=hidden, base=base)


def reader(module, hidden, cos, sin, cache, current, layer, prefill):
    from .inference import expanded_attention

    cfg = module.cfg
    mode = cfg.mode
    end = cache.length + hidden.shape[1]
    if mode == "yoco_swa":
        query = module.query(hidden, cos, sin)
        local = layer < cfg.self_layers
        if local:
            key, value = module.write(hidden, cos, sin)
            history = [cache.append_window((layer, name), x, cfg.local_window)
                       for name, x in zip(("k", "v"), (key, value))]
            if not prefill:
                key, value = history
        else:
            key, value = current["global"]
        legal = None
        if local and prefill:
            segments = torch.zeros(hidden.shape[:2], dtype=torch.long, device=hidden.device)
            legal = _local_legal(segments, cfg.local_window)
        return expanded_attention(query, key, value, cfg.head_dim ** -0.5, causal=prefill, legal=legal)

    if mode in {"clla_share2", "cla2_mha", "gqa"}:
        query, position = module.qpos(hidden, cos, sin)
        owner = layer if mode == "gqa" else layer - layer % 2
        if mode == "clla_share2":
            name = (owner, "latent")
            latent = (cache.append(name, module.write(hidden)) if layer == owner
                      else cache.history(name, end))
            key, value = module.decoder(latent)
        else:
            if layer == owner:
                key, value = module.write(hidden)
                key = cache.append((owner, "k"), key)
                value = cache.append((owner, "v"), value)
            else:
                key, value = (cache.history((owner, name), end) for name in ("k", "v"))
            if mode == "gqa":
                repeat = cfg.num_heads // cfg.kv_heads
                key, value = (t.repeat_interleave(repeat, dim=1) for t in (key, value))
    else:
        query, position = module.project_query_position(hidden, cos, sin)
        key, value, _ = module.content(hidden, current["embedding"], current["ids"], current["base"])
        key = cache.append((layer, "k"), key)
        value = cache.append((layer, "v"), value)
    pos = cache.append((layer, "position"), position)
    key = torch.cat((key, pos.expand(-1, cfg.num_heads, -1, -1)), dim=-1)
    return expanded_attention(query, key, value, (cfg.head_dim + cfg.position_dim) ** -0.5,
                              causal=prefill)
