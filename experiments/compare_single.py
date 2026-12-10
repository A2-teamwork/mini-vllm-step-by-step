"""Run from the repository root with python -m experiments.compare_single."""

import argparse
from collections import Counter
from contextlib import contextmanager
from itertools import zip_longest
import json
import os
from pathlib import Path

import torch
from transformers import AutoConfig, GenerationConfig

from mini_vllm import load_model


def record(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


@contextmanager
def stage(name):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    record(stage=name, status="start")
    try:
        yield
    finally:
        torch.cuda.synchronize()
        record(stage=name, allocated_peak_bytes=torch.cuda.max_memory_allocated(),
               reserved_peak_bytes=torch.cuda.max_memory_reserved())


@contextmanager
def observe(model, side):
    rows = []

    def capture(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        row = dict(ids=None if ids is None else ids.tolist(),
                   mask_shape=list(mask.shape) if isinstance(mask, torch.Tensor) else None,
                   mask_type=type(mask).__name__,
                   mask=mask.tolist() if isinstance(mask, torch.Tensor) and mask.ndim == 2 else None)
        rows.append(row)
        record(side=side, step=len(rows), **row)

    handle = model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        yield rows
    finally:
        handle.remove()


def check_rows(rows, ids, generated):
    assert len(rows) == len(generated), (len(rows), len(generated))
    for step, row in enumerate(rows):
        prefix = ids + generated[:step]
        assert row["ids"] == [prefix], (step + 1, row, prefix)
        assert row["mask_shape"] == [1, len(prefix)], ("mask pending", step + 1, row)
        assert row["mask"] == [[1] * len(prefix)], (step + 1, row)


def reference(model, ids, mask, config):
    return model.generate(
        input_ids=torch.tensor([ids], device=model.device),
        attention_mask=torch.tensor([mask], device=model.device),
        generation_config=config,
    )[0, len(ids):].tolist()


def compare(engine, ids, mask, config, limit):
    model = engine.backend.model
    config.max_new_tokens = limit
    record(reference_config=config.to_dict())
    with observe(model, "manual") as manual_rows:
        trace = engine._generate_ids(ids, mask, limit)
    with observe(model, "reference") as ref_rows:
        ref = reference(model, ids, mask, config)
    ref_stop = "eos" if ref and ref[-1] in engine.backend.eos_ids else "length"
    record(limit=limit, manual=trace.new_ids, reference=ref,
           manual_stop=trace.stop_reason, reference_stop=ref_stop)
    for step, (a, b) in enumerate(zip_longest(trace.new_ids, ref)):
        if a != b:
            record(first_difference=step + 1, prefix=ids + ref[:step],
                   input_length=len(ids) + step, manual_token=a, reference_token=b)
            raise AssertionError("token mismatch")
    assert len(trace.new_ids) == len(ref) == limit
    check_rows(manual_rows, ids, trace.new_ids)
    check_rows(ref_rows, ids, ref)


@torch.inference_mode()
def run(args):
    path = args.model_dir
    index = json.loads((path / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    tensor_bytes = int(index["metadata"]["total_size"])
    record(shards=len(shards), file_bytes=sum((path / f).stat().st_size for f in shards),
           tensor_bytes=tensor_bytes)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Bind one allocated GPU with CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info()
    record(visible=os.getenv("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(),
           free_bytes=free, total_bytes=total)
    errors = []
    try:
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        record(config_class=type(cfg).__name__, architectures=cfg.architectures)
    except ValueError as exc:
        errors.append(str(exc))
    if free <= tensor_bytes:
        errors.append("Available VRAM is insufficient for the full checkpoint at native dtype")
    if errors:
        raise RuntimeError("\n".join(errors))
    with stage("load"):
        engine = load_model(path, device="cuda:0", trust_local_tokenizer=args.trust_local_tokenizer,
                            max_model_len=args.max_model_len)
    backend = engine.backend
    model = backend.model
    record(model=type(model).__name__, tokenizer=type(backend.tokenizer).__name__,
           model_window=backend.max_model_len, service_window=engine.max_model_len)
    for name, tensors in [("parameters", model.parameters()), ("buffers", model.buffers())]:
        counts = Counter((str(t.device), str(t.dtype)) for t in tensors)
        record(group=name, placement={str(key): n for key, n in counts.items()})
        assert all(device == "cuda:0" for device, dtype in counts), counts
    ids, mask = backend.encode(args.prompt)
    record(prompt=args.prompt, input_ids=ids, attention_mask=mask)
    if len(ids) + 8 > engine.max_model_len:
        raise ValueError("the comparison needs room for the prompt and eight generated tokens")
    with stage("forward"):
        logits = backend.forward([ids], [mask])
        record(logits_shape=list(logits.shape), logits_dtype=str(logits.dtype))
        del logits
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=False,
                              temperature=1.0, top_p=1.0, top_k=0,
                              eos_token_id=sorted(backend.eos_ids),
                              pad_token_id=model.generation_config.pad_token_id,
                              bos_token_id=model.generation_config.bos_token_id,
                              max_new_tokens=8)
    with stage("confirm_prompt"):
        pilot = reference(model, ids, mask, config)
        record(pilot_ids=pilot)
        if len(pilot) != 8 or any(i in backend.eos_ids for i in pilot):
            raise ValueError("Choose another --prompt and repeat the comparison")
    for limit in (1, 8):
        with stage(f"compare_{limit}"):
            compare(engine, ids, mask, config, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", default="The first eight prime numbers are")
    parser.add_argument("--max-model-len", type=int, help="optional service window in tokens")
    parser.add_argument("--trust-local-tokenizer", action="store_true")
    run(parser.parse_args())
