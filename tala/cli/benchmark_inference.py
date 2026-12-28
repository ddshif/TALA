"""Benchmark cached forced continuation from a local or pinned model bundle."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from tala.inference import Inference,enable_fp32_residual
from tala.inference_benchmark import check_graph, check_repeats, measure_request
from tala.inference_grouping import COMPACT_GROUP_STRATEGIES
from tala.inference_memory_policy import MemoryPolicy
from tala.release import load_pretrained


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--revision")
    p.add_argument("--tokens",type=Path,required=True,help="2D integer .npy with prompt and continuation per row")
    p.add_argument("--backend",required=True)
    p.add_argument("--mode",choices=("eager","graph"),default="eager")
    p.add_argument("--prefill-ffn-tile",type=int,
                   help="limit the tokenwise FFN tile during prefill without changing attention")
    p.add_argument("--prefill-request-chunk",type=int,
                   help="prefill independent requests in subbatches into one preallocated cache")
    grouping=p.add_mutually_exclusive_group()
    grouping.add_argument("--compact-group-size",type=int,
                          help="number of requests sharing a compact Base dictionary view")
    grouping.add_argument("--compact-group-strategy",choices=COMPACT_GROUP_STRATEGIES,
                          help="choose singleton, contiguous four-request, or prefix-overlap grouping")
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--paper-single", action="store_true",
                   help="one or two isolated B=1 Table 24 measurements with a parity check")
    p.add_argument("--check-graph", action="store_true", help="compare eager and captured BF16 before timing")
    p.add_argument("--decode-workspace-mib", type=int,
                   help="set an explicit workspace cap for throughput-budgeted inference")
    p.add_argument("--system-extrapolation",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    ids=np.load(args.tokens,allow_pickle=False)
    if ids.ndim!=2 or not ids.size or ids.dtype.kind not in "iu" or not 0<args.steps<ids.shape[1]:
        p.error("expected a nonempty 2D integer array with positive prompt and decode lengths")
    try:
        check_repeats(ids.shape, args.steps, args.mode, args.repeats, args.paper_single)
    except ValueError as exc:
        p.error(str(exc))
    if args.check_graph and args.mode != "graph":
        p.error("--check-graph requires --mode graph")
    if not torch.cuda.is_available():
        p.error("this benchmark requires a CUDA device")
    policy = MemoryPolicy(strict_requested_backend=True)
    if args.decode_workspace_mib is not None:
        policy = MemoryPolicy(
            profile="throughput_budgeted",
            decode_workspace_cap_bytes=args.decode_workspace_mib * 2**20,
            strict_requested_backend=True,
        )
    model=load_pretrained(args.source,revision=args.revision,device="cuda")
    trained_context=model.config.context_length
    if ids.shape[1]>trained_context:
        if not args.system_extrapolation:
            p.error("the input exceeds the checkpoint context limit")
        model.config=replace(model.config,context_length=ids.shape[1])
        model.rotary.max_length=ids.shape[1]
    if ids.min()<0 or ids.max()>=model.config.vocab_size:
        p.error("token ID is outside the checkpoint vocabulary")
    device_ids=torch.tensor(ids,dtype=torch.long,device="cuda")
    frequencies=model.rotary.inv_freq.float().clone()
    model.to(dtype=torch.bfloat16)
    model.rotary.inv_freq=frequencies
    enable_fp32_residual(model,fp32_logits=getattr(model.config,"architecture","") in {
        "tala","lt_mla","lpt_mla","vanilla_lt"
    })
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    decoder=Inference(model,backend=args.backend,flash_prefill=True,
                      prefill_chunk_size=args.prefill_ffn_tile,compact_group_size=args.compact_group_size,
                      compact_group_strategy=args.compact_group_strategy,
                      prefill_batch_chunk_size=args.prefill_request_chunk,
                      memory_policy=policy)
    preflight = None
    if args.check_graph or args.paper_single:
        preflight = check_graph(decoder, device_ids, args.steps)
        torch.cuda.empty_cache()
    _,cache=decoder.prefill(device_ids[:,:-args.steps],capacity=ids.shape[1])
    start=ids.shape[1]-args.steps
    for i in range(start,start+min(args.steps,16)):
        decoder.decode(device_ids[:,i:i+1],cache)
    torch.cuda.synchronize()
    del cache
    rows=[]
    for _ in range(args.repeats):
        torch.cuda.empty_cache()
        rows.append(measure_request(decoder,device_ids,steps=args.steps,timing_mode=args.mode))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        graph_check=preflight, cuda=torch.version.cuda, warmup_steps=min(args.steps, 16),
        trained_context=trained_context,context=ids.shape[1],batch=ids.shape[0],backend=args.backend,
        timing_mode=args.mode,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        fp32_logits=model._fp32_logits,static_projection_bytes=decoder.static_projection_bytes,
        static_dictionary_bytes=decoder.static_dictionary_bytes,compact_group_size=decoder.compact_group_size,
        compact_group_strategy=args.compact_group_strategy,
        memory_policy=policy.as_dict(),
        prefill_ffn_tile=args.prefill_ffn_tile,prefill_request_chunk=args.prefill_request_chunk,
        median_tpot_ms=statistics.median(row["tpot_ms"] for row in rows),repeats=rows
    ),indent=2)+"\n")


if __name__=="__main__":
    main()
