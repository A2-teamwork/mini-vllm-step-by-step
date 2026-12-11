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
        positions = kwargs.get("position_ids")
        cache = kwargs.get("past_key_values")
        row = dict(ids=None if ids is None else ids.tolist(),
                   positions=None if positions is None else positions.tolist(),
                   cache_type=None if cache is None else type(cache).__name__,
                   cached_length=0 if cache is None else int(cache.get_seq_length()),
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


def compare_cached(engine, ids, mask, limit, dtype):
    tolerances = {torch.float32: (1e-5, 1e-5), torch.bfloat16: (0.25, 0.02)}
    atol, rtol = tolerances[dtype]
    model = engine.backend.model
    with observe(model, "recompute") as full_rows:
        full = engine._generate_ids(ids, mask, limit, use_cache=False, capture_logits=True)
    with observe(model, "incremental") as rows:
        inc = engine._generate_ids(ids, mask, limit, use_cache=True, capture_logits=True)
    record(input_ids=ids, limit=limit, full_lengths=full.input_lengths, cached_lengths=inc.input_lengths,
           full_ids=full.new_ids, incremental_ids=inc.new_ids, stops=[full.stop_reason, inc.stop_reason])
    check_rows(full_rows, ids, full.new_ids)
    for i, (a, b) in enumerate(zip_longest(full.new_ids, inc.new_ids)):
        row = rows[i] if i < len(rows) else {}
        context = ids + full.new_ids[:i]
        query = context if i == 0 else context[-1:]
        diagnostic = dict(step=i+1, full_input_length=len(context), incremental=row,
                          full_token=a, incremental_token=b)
        assert a == b, diagnostic
        assert row["ids"] == [query] and row["mask"] == [[1] * len(context)], diagnostic
        start = len(context) - len(query)
        assert row["positions"] == [list(range(start, len(context)))], diagnostic
        assert row["cached_length"] == start and (row["cache_type"] is None) == (i == 0), diagnostic
        expected = torch.tensor(full.last_logits[i], dtype=torch.float32)
        actual = torch.tensor(inc.last_logits[i], dtype=torch.float32)
        record(**diagnostic, max_abs=(actual - expected).abs().max().item(), atol=atol, rtol=rtol)
        try:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        except AssertionError as exc:
            # Independently let the library build the positions and manage its cache.
            config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=limit,
                                      eos_token_id=sorted(engine.backend.eos_ids),
                                      pad_token_id=model.generation_config.pad_token_id,
                                      return_dict_in_generate=True, output_logits=True)
            native = model.generate(input_ids=torch.tensor([ids], device=model.device),
                                    attention_mask=torch.tensor([mask], device=model.device),
                                    generation_config=config)
            native_scores = native.logits[i][0].float().cpu()
            record(**diagnostic, native_ids=native.sequences[0, len(ids):].tolist(),
                   native_cached_vs_incremental_max_abs=(native_scores - actual).abs().max().item(),
                   native_cached_vs_full_max_abs=(native_scores - expected).abs().max().item())
            raise AssertionError(f"{diagnostic}\n{exc}") from exc
    assert full.stop_reason == inc.stop_reason and len(rows) == len(full_rows) == limit


def compare(engine, ids, mask, config, limit):
    model = engine.backend.model
    config.max_new_tokens = limit
    record(reference_config=config.to_dict())
    with observe(model, "manual") as manual_rows:
        trace = engine._generate_ids(ids, mask, limit, use_cache=False)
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
        dtype = logits.dtype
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
    if args.compare_cache:
        if len(ids) < 3:
            raise ValueError("the three-token comparison needs at least three prompt tokens")
        failures = []
        for prefix, bits, limit in [(ids[:3], mask[:3], 3), (ids, mask, 1), (ids, mask, 8)]:
            with stage(f"cache_{len(prefix)}_{limit}"):
                try:
                    compare_cached(engine, prefix, bits, limit, dtype)
                except AssertionError as exc:
                    failures.append(str(exc))
                    record(limit=limit, first_difference=str(exc))
        if failures:
            raise AssertionError("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", default="The first eight prime numbers are")
    parser.add_argument("--max-model-len", type=int, help="optional service window in tokens")
    parser.add_argument("--trust-local-tokenizer", action="store_true")
    parser.add_argument("--compare-cache", action="store_true")
    run(parser.parse_args())
