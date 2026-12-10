"""Exercise the inference buckets through packed model forward entry points."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

from tala.baseline_config import BaselineConfig
from tala.config import TALAConfig
from tala.models.baseline_transformer import build_baseline_model
from tala.models.loop_transformer import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this regression requires CUDA")
    device=torch.device("cuda:0")
    torch.manual_seed(20261208)
    common=dict(vocab_size=257,num_layers=2,hidden_size=128,num_heads=2,
                head_dim=64,position_dim=32,ffn_hidden_size=256,recursions=2,context_length=384)
    cases = (
        ("TALA",build_model,TALAConfig(base_width=128,stage_widths=(32,32),group_span=2,**common)),
        ("SWA",build_model,TALAConfig(architecture="tala_swa",base_width=128,stage_widths=(32,32),
                                      local_window=64,group_span=2,**common)),
        ("LPT",build_baseline_model,BaselineConfig(architecture="lpt_mla",latent_width=48,**common)),
    )
    rows=[]
    last=()
    with torch.inference_mode():
        for label,builder,config in cases:
            reference=builder(config).to(device,dtype=torch.bfloat16).eval()
            candidate=builder(replace(config,backend="flex")).to(device,dtype=torch.bfloat16).eval()
            candidate.load_state_dict(reference.state_dict(),strict=True)
            for length,batch in ((64,1),(128,1),(192,2),(256,1)):
                all_rows=torch.arange(length,device=device)[None].expand(batch,-1)
                # Two document layouts in the same compiled shape.
                for boundary in (32,47):
                    segments=all_rows//boundary
                    positions=all_rows.remainder(boundary)
                    ids=torch.randint(0,257,(batch,length),device=device)
                    expected=reference(ids,segments,positions)
                    no_mask=RuntimeError("inference unexpectedly materialized a dense document mask")
                    with (
                        warnings.catch_warnings(record=True) as emitted,
                        patch("tala.models.attention.tala.causal_document_mask",side_effect=no_mask),
                        patch("tala.models.attention.tala_swa.causal_document_mask",side_effect=no_mask),
                        patch("tala.models.attention.baselines.causal_document_mask",side_effect=no_mask),
                    ):
                        warnings.simplefilter("always")
                        actual=candidate(ids,segments,positions)
                    rms=float((actual.float()-expected.float()).square().mean().sqrt()
                              /expected.float().square().mean().sqrt())
                    messages=[str(w.message) for w in emitted]
                    passed=rms<=.02 and not any("unfused" in w for w in messages)
                    rows.append(dict(model=label,length=length,batch=batch,boundary=boundary,
                                     relative_rms=rms,warnings=messages,passed=passed))
                    if label=="LPT" and length==256:
                        last=(candidate,ids,segments,positions)
        # The trace checks actual generated kernel activity separately from timing.
        kernels=[]
        profile_error=None
        try:
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
                last[0](*last[1:])
                torch.cuda.synchronize()
            kernels=sorted({e.name for e in trace.events() if str(e.device_type).endswith("CUDA")})
        except (RuntimeError,AttributeError) as exc:
            profile_error=repr(exc)
    result=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),rows=rows,
                cuda_kernel_names=kernels,profiler_error=profile_error,
                passed=all(r["passed"] for r in rows))
    _,builder,config=cases[0]
    reference=builder(config).to(device,dtype=torch.bfloat16).train()
    candidate=builder(replace(config,backend="flex")).to(device,dtype=torch.bfloat16).train()
    candidate.load_state_dict(reference.state_dict(),strict=True)
    ids=torch.randint(0,257,(1,64),device=device)
    slots=torch.arange(64,device=device)[None]
    losses=[]
    for model in (reference,candidate):
        outputs=model(ids,slots//32,slots%32)
        loss=torch.nn.functional.cross_entropy(outputs[:,:-1].float().flatten(0,1),ids[:,1:].flatten())
        loss.backward()
        losses.append(float(loss.detach()))
    gradients={}
    for label,get in (
        ("q_proj",lambda model:model.layers[0].attention.q_proj.weight.grad),
        ("base_writer",lambda model:model.layers[0].attention.banks["1"].down.weight.grad),
    ):
        expected=get(reference).float()
        actual=get(candidate).float()
        gradients[label]=float((actual-expected).norm()/expected.norm().clamp_min(1e-8))
    checked=abs(losses[0]-losses[1])<=.01 and max(gradients.values())<=.03
    result["packed_backward_regression"]=dict(losses=losses,gradient_relative_rms=gradients,
                                               optimizer_updates=0,passed=checked)
    result["passed"] = result["passed"] and checked
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
