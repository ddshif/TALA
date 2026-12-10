"""Tensor Core absorbed GEMM with a bounded score/probability buffer."""

import torch

from .inference_triton_grouped import _project_bf16, _project_fp32_input


MAX_WORKSPACE = 256 * 2**20


def _bmm_fp32(lhs, rhs):
    return torch.bmm(lhs, rhs, out_dtype=torch.float32)


def bmm_absorbed(query, position, latents, codecs, *, scale, legal=None, compensated=False,
                 score_tile=None, kernel_observation=None, full_value_projection=False,
                 full_value_sum=False, full_query=False, fused_probability_parts=False,
                 fused_score_prepare=False, device_position=None, fused_score_sum=False,
                 fused_value_limb_prep=False, fused_value_readout=False, packed_value_gemm=False,
                 packed_query_gemm=False, packed_value_up=False, canonical_blocked=False, workspace_limit_bytes=MAX_WORKSPACE):
    """Preserve separate BF16 histories and a single FP32 masked softmax."""
    batch, heads, query_count, query_width = query.shape
    length = position.shape[-2]
    if query_count != 1 or not length or len(latents) not in (1, 2):
        raise ValueError("absorbed GEMM requires one query and initialized history")
    if any(x.dtype != torch.bfloat16 for x in (query, position, *latents)):
        raise ValueError("absorbed GEMM requires BF16 inputs")
    if len(codecs) != len(latents) or any(x.shape[:2] != (batch, length) for x in latents):
        raise ValueError("mismatched position, latent, or codec shape")
    width = sum(x.shape[-1] for x in latents)
    small_buffers = 32 * batch * heads * (width + query_width)
    query_residual = compensated or full_query
    prob_residual = compensated or full_value_sum
    value_projection = compensated or full_value_projection or full_value_sum
    if fused_probability_parts and not prob_residual:
        raise ValueError("fused probability storage requires compensated value weights")
    if (fused_score_prepare and not fused_probability_parts) or (device_position is not None and not fused_score_prepare):
        raise ValueError("device-side score preparation requires fused probability storage")
    if fused_score_sum and (not fused_score_prepare or len(latents) != 2 or score_tile
                            or query_residual != packed_query_gemm):
        raise ValueError("fused score addition requires two unchunked content scores in the selected layout")
    if packed_query_gemm and (not fused_score_sum or not query_residual):
        raise ValueError("packed query GEMM requires compensated projection and fused score sum")
    if fused_value_limb_prep and not prob_residual:
        raise ValueError("fused weighted Value preparation requires compensated products")
    if fused_value_readout and (not fused_value_limb_prep or len(latents) != 2):
        raise ValueError("fused Value readout requires two compensated content branches")
    if packed_value_gemm and (not fused_probability_parts or not fused_value_limb_prep):
        raise ValueError("packed Value GEMM requires fused probability and Value preparation")
    if packed_value_up and (not packed_value_gemm or not fused_value_readout):
        raise ValueError("packed Value projection requires packed Value GEMM and fused readout")
    if canonical_blocked and (not score_tile or not packed_value_up or len(latents) != 2
                              or length > 4096 or legal is not None):
        raise ValueError("canonical blocked Value requires two tiled content histories and a prefix mask")
    score_buffers = (14 if prob_residual else 8) * batch * heads * length
    if fused_score_sum:
        score_buffers += 8 * batch * heads * length
    if packed_query_gemm:
        score_buffers += 8 * batch * heads * length
    if fused_value_limb_prep:
        small_buffers += 4 * batch * heads * width
    if fused_value_readout:
        small_buffers += 16 * batch * heads * query_width
    if score_buffers + small_buffers > workspace_limit_bytes:
        raise ValueError(f"WORKSPACE_POLICY_LIMIT: absorbed GEMM needs {score_buffers + small_buffers} bytes; cap={workspace_limit_bytes}")

    pos_width = position.shape[-1]
    content = query[:, :, 0, :-pos_width]
    pos_q = query[:, :, 0, -pos_width:]
    scores = None if score_tile else _bmm_fp32(pos_q, position[:, 0].transpose(-1, -2))
    values = []
    queries = []
    score_terms = [] if fused_score_sum else None
    for latent, codec in zip(latents, codecs, strict=True):
        if codec.up_k.bias is not None or codec.up_v.bias is not None:
            raise ValueError("biased codecs are unsupported")
        shape = heads, content.shape[-1], latent.shape[-1]
        keys = codec.up_k.weight.reshape(shape)
        values.append(codec.up_v.weight.reshape(shape))
        # A small residual keeps the FP32 query projection without promoting
        # the entire compressed history to FP32.
        absorbed = _project_bf16(content, keys)
        if packed_query_gemm:
            from .inference_probability_parts import pack_query_limbs

            score_terms.append(_bmm_fp32(pack_query_limbs(absorbed), latent.transpose(-1, -2)))
            continue
        rounded = absorbed.to(torch.bfloat16)
        if score_tile:
            queries.append(absorbed if query_residual else rounded)
            continue
        transposed = latent.transpose(-1, -2)
        contribution = _bmm_fp32(rounded, transposed)
        if fused_score_sum:
            score_terms.append(contribution)
        else:
            scores.add_(contribution)
        del contribution
        if query_residual:
            residual = (absorbed - rounded.float()).to(torch.bfloat16)
            scores.add_(_bmm_fp32(residual, transposed))

    if score_tile:
        from .inference_tiled_score import grouped_scores

        scores = grouped_scores(queries, pos_q, latents, position, compensated=query_residual,
                                tile=score_tile, kernel_observation=kernel_observation)
    if canonical_blocked:
        from .inference_direct_av import blocked_value_products
        from .inference_probability_parts import canonical_tiled_softmax_parts

        rounded = canonical_tiled_softmax_parts(scores, scale, device_position)
        del scores
        residual = None
        blocked_products = blocked_value_products(rounded, *latents, device_position=device_position)
    else:
        blocked_products = None
        if fused_score_prepare:
            from .inference_probability_parts import prepare_decode_scores_

            prepare_decode_scores_(scores, scale, legal=legal, device_position=device_position,
                                   score_terms=score_terms, packed_query_scores=packed_query_gemm)
            del score_terms
        else:
            scores.mul_(scale)
            if legal is not None:
                keep = legal.squeeze(-2)
                scores.masked_fill_(~keep, -torch.inf)
                has_values = keep.any(dim=-1, keepdim=True)
                scores.masked_fill_(~has_values, 0)
        probs = torch.softmax(scores, dim=-1)
        del scores
        if legal is not None and not fused_score_prepare:
            probs.masked_fill_(~keep, 0)
        if fused_probability_parts:
            from .inference_probability_parts import probability_parts

            rounded, residual = probability_parts(probs, legal=legal if fused_score_prepare else None,
                                                   device_position=device_position, packed=packed_value_gemm)
        else:
            rounded = probs.to(torch.bfloat16)
            residual = (probs - rounded.float()).to(torch.bfloat16) if prob_residual else None
        del probs

    outputs = []
    projected_parts = [] if fused_value_readout else None
    for index, (latent, value_weight) in enumerate(zip(latents, values, strict=True)):
        weighted = _bmm_fp32(rounded, latent) if blocked_products is None else blocked_products[index]
        if fused_value_limb_prep:
            from .inference_probability_parts import combine_value_parts

            high, low = combine_value_parts(
                weighted, None if packed_value_gemm else _bmm_fp32(residual, latent),
                packed_projection=packed_value_up,
            )
            projection = value_weight.transpose(-1, -2)
            if packed_value_up:
                projected_parts.append(_bmm_fp32(high, projection))
                continue
            high_output = _project_bf16(high, projection)
            low_output = _project_bf16(low, projection)
            if fused_value_readout:
                projected_parts.extend((high_output, low_output))
                continue
            output = high_output + low_output
        else:
            if residual is not None:
                weighted.add_(_bmm_fp32(residual, latent))
            if value_projection:
                output = _project_fp32_input(weighted, value_weight.transpose(-1, -2))
            else:
                output = torch.einsum("bhr,hdr->bhd", weighted.to(torch.bfloat16), value_weight)
        outputs.append(output)
    if fused_value_readout:
        if packed_value_up:
            from .inference_probability_parts import combine_packed_projected_values

            return combine_packed_projected_values(*projected_parts)
        from .inference_probability_parts import combine_projected_values

        return combine_projected_values(*projected_parts)
    return sum(outputs).unsqueeze(2).to(query.dtype)
