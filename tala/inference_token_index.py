"""Request-local shared Base with token-level score and value aggregation."""
import torch


class TokenIndexedBase:
    """Cache one native Base row per token type within an independent-request batch."""

    def __init__(self, tokens, base, *, capacity, vocab_size):
        flat = tokens.flatten()
        types, inverse = torch.unique(flat, sorted=True, return_inverse=True)
        unique = types.numel()
        batch, length = tokens.shape
        self.position_slots = torch.empty((batch, capacity), dtype=torch.long, device=flat.device)
        self.position_slots[:, :length].copy_(inverse.reshape_as(tokens))
        self.type_slots = torch.full((vocab_size,), -1, dtype=torch.long, device=flat.device)
        self.type_slots[types] = torch.arange(unique, device=flat.device)
        first = torch.full((unique,), flat.numel(), dtype=torch.long, device=flat.device)
        first.scatter_reduce_(0, inverse, torch.arange(flat.numel(), device=flat.device),
                              reduce="amin", include_self=True)
        max_slots = min(vocab_size, unique + batch * (capacity - length))
        self.values = base.new_zeros((max_slots, base.shape[-1]))
        self.values[:unique].copy_(base.reshape(flat.numel(), -1).index_select(0, first))
        self.next_slot = torch.tensor(unique, dtype=torch.long, device=flat.device)
        self.decoded = {}

    def append(self, tokens, base, position):
        ids = tokens[:, 0]
        cached = self.type_slots.index_select(0, ids)
        ranks = torch.arange(ids.numel(), device=ids.device)
        first = torch.where(ids[:, None] == ids[None, :], ranks[None, :], ids.numel()).amin(-1)
        unseen = cached < 0
        novel = unseen & (ranks == first)
        new_slots = self.next_slot + novel.long().cumsum(0) - 1
        slots = torch.where(unseen, new_slots.index_select(0, first), cached)
        # Scatter aliases always write the same content, including repeated requests.
        values = torch.where(unseen[:, None], base[:, 0].index_select(0, first),
                             self.values.index_select(0, slots))
        self.values.index_copy_(0, slots, values)
        self.type_slots.scatter_(0, ids, slots)
        self.position_slots[:, position].copy_(slots)
        self.next_slot.add_(novel.sum())
        return slots, unseen

    def tensors(self):
        tensors = dict(type_slots=self.type_slots,position_slots=self.position_slots,
                       unique_base=self.values,next_slot=self.next_slot)
        for layer,(key,value) in self.decoded.items():
            tensors[f"base_keys_{layer}"] = key
            tensors[f"base_values_{layer}"] = value
        return tensors

    def cache_decoded(self, layer, codec, update=None):
        """Materialize Base K/V only for this batch's dictionary slots."""
        if update is None:
            self.decoded[layer] = tuple(t[0].contiguous() for t in codec.decode(self.values[None]))
            return
        slots, unseen = update
        projected = codec.decode(self.values.index_select(0,slots)[None])
        for table,new in zip(self.decoded[layer],projected,strict=True):
            previous = table.index_select(-2,slots)
            table.index_copy_(-2,slots,torch.where(unseen[None,:,None],new[0],previous))


def token_indexed_attention(query, position, base, stages, codecs, *, scale, layer=None):
    """Compute one softmax, reusing Base scores and aggregating Base probability mass."""
    heads = query.shape[1]
    width = query.shape[-1] - position.shape[-1]
    length = position.shape[-2]
    content = query[..., :width].squeeze(-2).float()
    pos_query = query[..., width:].squeeze(-2).float()
    if any(codec.up_k.bias is not None or codec.up_v.bias is not None for codec in codecs):
        raise ValueError("token-indexed attention requires bias-free up projections")
    base_codec, *stage_codecs = codecs
    if layer is None:
        wk = base_codec.up_k.weight.reshape(heads,width,-1).float()
        wv = base_codec.up_v.weight.reshape_as(wk).float()
        query_base = torch.einsum("bhd,hdr->bhr",content,wk)
        values = base.values.float()
        beta = query_base @ values.transpose(-1,-2)
    else:
        base_keys,base_values = base.decoded[layer]
        beta = torch.einsum("bhd,hud->bhu",content,base_keys.float())
    slots = base.position_slots[:, None, :length].expand(-1, heads, -1)
    logits = beta.gather(-1, slots) + pos_query @ position.squeeze(1).float().transpose(-1, -2)
    stage_weights = []
    for latent, codec in zip(stages, stage_codecs, strict=True):
        wk_stage = codec.up_k.weight.reshape(heads, width, -1).float()
        q_stage = torch.einsum("bhd,hdr->bhr", content, wk_stage)
        logits = logits + q_stage @ latent.float().transpose(-1, -2)
        stage_weights.append(codec.up_v.weight.reshape_as(wk_stage).float())
    weights = (logits * scale).softmax(-1)
    alpha = torch.zeros_like(beta).scatter_add_(-1, slots, weights)
    output = (torch.einsum("bhr,hdr->bhd",alpha @ values,wv) if layer is None else
              torch.einsum("bhu,hud->bhd",alpha,base_values.float()))
    for latent, stage_wv in zip(stages, stage_weights, strict=True):
        output = output + torch.einsum("bhr,hdr->bhd", weights @ latent.float(), stage_wv)
    return output.unsqueeze(-2).to(query.dtype)
