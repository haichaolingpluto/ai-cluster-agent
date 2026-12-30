#!/usr/bin/env python3
"""Capture a real single-device CUDA profiler trace; never a two-rank template."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function

def capture(output):
    root = Path(output).resolve()
    if root.exists():
        raise ValueError("output exists")
    root.mkdir(parents=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one available CUDA device")
    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    steps = []
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for step in range(2):
            generator = torch.Generator(device=device).manual_seed(10000 + step)
            x = torch.randn(4, 8, generator=generator, device=device)
            y = torch.randn(4, 4, generator=generator, device=device)
            optimizer.zero_grad(set_to_none=True)
            with record_function("single_card_compute"):
                loss = torch.nn.functional.mse_loss(model(x), y)
                loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            steps.append({"iteration": step, "loss": float(loss.detach().cpu()),
                           "input_shape": list(x.shape), "target_shape": list(y.shape)})
    prof.export_chrome_trace(str(root / "cuda-profiler.json"))
    metadata = {
        "schema_version": 1,
        "kind": "observed_single_gpu_cuda_capture",
        "status": "single_gpu_cuda_observed",
        "framework": "pytorch",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device": {"index": 0, "name": torch.cuda.get_device_name(0),
                   "capability": list(torch.cuda.get_device_capability(0))},
        "model": "tiny_mlp_8_16_4",
        "input_shape": [4, 8],
        "iterations": 2,
        "rank_count": 1,
        "capture_tool": "torch.profiler CPU+CUDA",
        "steps": steps,
        "gpu_template_bindable": False,
        "communication": {"collective_captured": False, "reason": "single process; no second GPU/rank"},
        "boundary": "actual single-device CUDA execution and profiler evidence; synthetic tiny MLP; not BERT, not a two-rank training capture, no simulated duration, no Accel-Sim binding",
        "artifacts": {"cuda-profiler.json": hashlib.sha256((root / "cuda-profiler.json").read_bytes()).hexdigest()},
    }
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    return metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(capture(args.output), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
