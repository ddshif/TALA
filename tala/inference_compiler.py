"""Explicit, bounded FlexAttention compilation for inference callers."""
from functools import lru_cache
from types import FunctionType

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def _call_flex(query, key, value, block_mask, scale):
    return flex_attention(query, key, value, block_mask=block_mask, scale=scale)


def _mask_signature(mapping):
    constants=tuple(cell.cell_contents for cell in getattr(mapping,"__closure__",()) or ()
                    if isinstance(cell.cell_contents,(int,bool,float,str)))
    return getattr(mapping,"__code__",type(mapping)),constants


def _call_mask(mapping,batch,query_length,key_length,device):
    return create_block_mask(mapping,B=batch,H=None,Q_LEN=query_length,KV_LEN=key_length,device=device)


@lru_cache(maxsize=24)
def _compile_mask_bucket(_signature):
    function=FunctionType(_call_mask.__code__.replace(),_call_mask.__globals__)
    return torch.compile(function,dynamic=False,fullgraph=True)


def compiled_block_mask(mapping,*,batch,query_length,key_length,device):
    """Compile mask generation in an explicit shape bucket as well."""
    scope=batch,query_length,key_length,device,torch.is_inference_mode_enabled(),_mask_signature(mapping)
    return _compile_mask_bucket(scope)(mapping,batch,query_length,key_length,device)


@lru_cache(maxsize=24)
def _compile_bucket(_signature):
    # Dynamo's frame cache is keyed by code identity. Give independent shape
    # buckets distinct code objects instead of exhausting a shared frame limit.
    function = FunctionType(_call_flex.__code__.replace(), _call_flex.__globals__)
    return torch.compile(function, dynamic=False, fullgraph=True)


def compiled_flex_attention(query, key, value, *, block_mask=None, scale=None):
    """Run compiled FlexAttention or propagate the compilation failure."""
    if not query.is_cuda or torch.is_grad_enabled():
        raise ValueError("compiled inference FlexAttention requires CUDA and disabled gradients")
    tensors = (query, key, value)
    layout = tuple((tuple(t.shape), tuple(t.stride()), t.device, t.dtype) for t in tensors)
    mask = None
    if block_mask is not None:
        mapping = block_mask.mask_mod
        metadata = tuple((name,tuple(x.shape),tuple(x.stride()),x.dtype) for name in (
            "kv_num_blocks","kv_indices","full_kv_num_blocks","full_kv_indices",
            "q_num_blocks","q_indices","full_q_num_blocks","full_q_indices"
        ) if (x:=getattr(block_mask,name,None)) is not None)
        mask = (tuple(block_mask.shape),tuple(block_mask.BLOCK_SIZE),metadata,
                _mask_signature(mapping))
    signature = layout, mask, scale, torch.is_inference_mode_enabled()
    return _compile_bucket(signature)(query, key, value, block_mask, scale)
