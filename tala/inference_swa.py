"""Overlapping R1 global slots and per-recursion sliding local slots."""
import torch
from torch.nn import functional as F

from .inference import absorbed_attention, expanded_attention
from .models.components import apply_rope


def _local_state(query, key, value, scale, legal=None):
    logits = (query.float() @ key.float().transpose(-1,-2))*scale
    if legal is not None:
        logits = logits.masked_fill(~legal, -torch.inf)
    return logits.softmax(-1) @ value.float(), logits.logsumexp(-1)


def _merge(left, right):
    out_g, lse_g = left
    out_l, lse_l = right
    norm = torch.logaddexp(lse_g,lse_l)
    return out_g*(lse_g-norm).exp().unsqueeze(-1) + out_l*(lse_l-norm).exp().unsqueeze(-1)


def flash_joint_prefill(q, global_k, global_v, local_k, local_v, *, window, scale):
    from flashinfer import merge_state, single_prefill_with_kv_cache
    pad = (-q.shape[-1]) % 64
    width = q.shape[-1]+pad
    if width > 128:
        raise ValueError("SWA FlashInfer prefill supports padded head width at most 128")
    results = []
    for qs, gk, gv, lk, lv in zip(q, global_k, global_v, local_k, local_v, strict=True):
        qs = F.pad(qs.transpose(0,1), (0,pad)).contiguous()
        heads = []
        for k,v,w in ((gk,gv,-1),(lk,lv,window-1)):
            keys = F.pad(k.transpose(0,1), (0,width-k.shape[-1])).contiguous()
            values = F.pad(v.transpose(0,1), (0,width-v.shape[-1])).contiguous()
            heads.append(single_prefill_with_kv_cache(
                qs,keys,values,causal=True,window_left=w,sm_scale=scale,
                return_lse=True,backend="fa2"))
        output, _ = merge_state(*heads[0],*heads[1])
        results.append(output[..., :local_v.shape[-1]].transpose(0,1))
    return torch.stack(results)


def _compressed_global(decoder,q,position,latents,codecs,scale,*,return_state=False):
    if decoder.backend == "swa_triton":
        from .inference_triton import triton_absorbed
        return triton_absorbed(q, position, latents, codecs, scale=scale, fused_merge=True,
                               return_state=return_state)
    if decoder.backend == "swa_compensated":
        from .inference_triton_grouped import triton_absorbed
        return triton_absorbed(q, position, latents, codecs, scale=scale, fused_merge=True,
                               return_state=return_state, compensated=True)
    return absorbed_attention(q,position,latents,codecs,scale=scale,return_state=return_state)


def _position_key(attention, hidden, cos, sin, dtype):
    return apply_rope(attention.position_k(hidden).unsqueeze(1),
                      cos.to(hidden.dtype),sin.to(hidden.dtype)).to(dtype)


def reader(decoder, attention, hidden, cos, sin, cache, current, layer, recursion, prefill):
    cfg = decoder.config
    tala = decoder.architecture=="tala_swa"
    stage_codec = attention.stage_shared if tala else attention.banks["1"]
    base_codec = attention.base_bank if tala else None
    q = attention._query(hidden,cos,sin)
    end = cache.length+q.shape[-2]
    scale = (cfg.head_dim+cfg.position_dim)**-.5
    stage_key = (layer,1,"global_stage")
    position_key = (layer,1,"global_position")
    base_history, base_new = None, None
    if base_codec is not None:
        if layer==0 and recursion==1:
            cache.append((0,1,"base"),base_codec.write(hidden))
        base_history = cache.history((0,1,"base"),end)
        base_new = base_history[..., -q.shape[-2]:, :]
    stage = stage_codec.write(hidden)
    position = _position_key(attention,hidden,cos,sin,q.dtype)
    if recursion==1:
        global_stage = cache.append(stage_key,stage)
        global_position = cache.append(position_key,position)
    else:
        global_stage = cache.history(stage_key,end)
        global_position = cache.history(position_key,end)
    latent_banks = [global_stage] if base_history is None else [base_history,global_stage]
    codecs = [stage_codec] if base_codec is None else [base_codec,stage_codec]
    if recursion==1:
        if not prefill and decoder.backend!="swa_reconstruct":
            return _compressed_global(decoder,q,global_position,latent_banks,codecs,scale)
        gk,gv = decoder._expanded(latent_banks,codecs,global_position)
        if prefill and cfg.num_layers*(gk.numel()+gv.numel())*gk.element_size()<=2**30:
            current[(layer,"expanded_global")] = gk,gv
        return expanded_attention(q,gk,gv,scale,causal=prefill,
                                  flash=decoder.flash_prefill and prefill)
    lk,lv = stage_codec.decode(stage)
    if base_codec is not None:
        key = (layer,"base_now")
        if key in current:
            bk,bv = current[key]
        else:
            bk,bv = base_codec.decode(base_new)
            live_bytes = 2*bk.numel()*bk.element_size()*cfg.num_layers
            if live_bytes <= 2**30:
                current[key] = bk,bv
        lk,lv = lk+bk,lv+bv
    lk = torch.cat((lk,position.expand(-1,q.shape[1],-1,-1)),dim=-1)
    local_k = cache.append_window((layer,recursion,"local_key"),lk,cfg.local_window)
    local_v = cache.append_window((layer,recursion,"local_value"),lv,cfg.local_window)
    if prefill:
        saved = current.get((layer,"expanded_global"))
        gk,gv = saved if saved is not None else decoder._expanded(latent_banks,codecs,global_position)
        if decoder.flash_prefill:
            return flash_joint_prefill(q,gk,gv,lk,lv,window=cfg.local_window,scale=scale)
        p = torch.arange(q.shape[-2],device=q.device)
        delta = p[:,None]-p[None,:]
        g = _local_state(q,gk,gv,scale,delta>=0)
        l = _local_state(q,lk,lv,scale,(delta>=0)&(delta<cfg.local_window))
    else:
        if decoder.backend!="swa_reconstruct":
            g = _compressed_global(decoder,q,global_position,latent_banks,codecs,scale,return_state=True)
        else:
            gk,gv = decoder._expanded(latent_banks,codecs,global_position)
            g = _local_state(q,gk,gv,scale)
        l = _local_state(q,local_k,local_v,scale)
    return _merge(g,l).to(q.dtype)
