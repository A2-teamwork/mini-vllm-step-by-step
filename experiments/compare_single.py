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


def check_gdn_kernels(chunk, recurrent, q, k, v, g, beta):
    """Compare time-aligned outputs and the carried state on identical inputs."""
    options = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    expected, final_state = chunk(q, k, v, g=g, beta=beta, initial_state=None, **options)
    state = None
    outputs = []
    for t in range(q.shape[1]):
        step = slice(t, t + 1)
        output, state = recurrent(q[:, step], k[:, step], v[:, step], g=g[:, step],
                                  beta=beta[:, step], initial_state=state, **options)
        outputs.append(output)
    for name, actual, target in [("outputs", torch.cat(outputs, dim=1), expected),
                                 ("final_state", state, final_state)]:
        actual, target = actual.float(), target.float()
        record(gdn=name, shape=list(actual.shape), max_abs=(actual - target).abs().max().item())
        torch.testing.assert_close(actual, target, rtol=0.06, atol=0.1,
                                   msg=lambda message: f"GDN {name}: {message}")


def check_qwen_gdn(model):
    layer = next(m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")
                 and hasattr(m, "recurrent_gated_delta_rule"))
    rng = torch.Generator(device=model.device).manual_seed(42)
    shape = (1, 8, layer.num_v_heads)
    def sample(width):
        return torch.randn((*shape, width), device=model.device, dtype=torch.bfloat16, generator=rng)

    g = -torch.rand(shape, device=model.device, generator=rng)
    beta = torch.rand(shape, device=model.device, generator=rng).bfloat16()
    check_gdn_kernels(layer.chunk_gated_delta_rule, layer.recurrent_gated_delta_rule,
                      sample(layer.head_k_dim), sample(layer.head_k_dim), sample(layer.head_v_dim), g, beta)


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
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=limit,
                              eos_token_id=sorted(engine.backend.eos_ids) or None,
                              pad_token_id=model.generation_config.pad_token_id,
                              return_dict_in_generate=True, output_logits=True)
    native = model.generate(input_ids=torch.tensor([ids], device=model.device),
                            attention_mask=torch.tensor([mask], device=model.device),
                            generation_config=config)
    native_ids = native.sequences[0, len(ids):].tolist()
    assert len(native_ids) == len(native.logits) == len(rows) == len(full_rows) == limit
    for i, (a, b) in enumerate(zip_longest(full.new_ids, inc.new_ids)):
        row = rows[i] if i < len(rows) else {}
        context = ids + full.new_ids[:i]
        query = context if i == 0 else context[-1:]
        diagnostic = dict(step=i+1, full_input_length=len(context), incremental=row,
                          full_token=a, incremental_token=b)
        assert a == b == native_ids[i], {**diagnostic, "native_token": native_ids[i]}
        assert row["ids"] == [query] and row["mask"] == [[1] * len(context)], diagnostic
        start = len(context) - len(query)
        assert row["positions"] == [list(range(start, len(context)))], diagnostic
        assert row["cached_length"] == start and (row["cache_type"] is None) == (i == 0), diagnostic
        expected = torch.tensor(full.last_logits[i], dtype=torch.float32)
        actual = torch.tensor(inc.last_logits[i], dtype=torch.float32)
        native_scores = native.logits[i][0].float().cpu()
        assert torch.isfinite(expected).all() and torch.isfinite(actual).all(), diagnostic
        record(**diagnostic, native_max_abs=(actual - native_scores).abs().max().item(),
               recompute_max_abs=(actual - expected).abs().max().item(),
               outside_old_threshold=(~torch.isclose(actual, expected, atol=atol, rtol=rtol)).sum().item())
        same_path_tol = 0 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(actual, native_scores, atol=same_path_tol, rtol=same_path_tol,
                                   msg=lambda message: f"{diagnostic}\n{message}")
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert full.stop_reason == inc.stop_reason and len(rows) == len(full_rows) == limit


def compare_fixed_batch(engine, inputs, limit):
    """Compare each batch row with its independent cached greedy run."""
    singles = [engine._generate_ids(ids, mask, limit) for ids, mask in inputs]
    with observe(engine.backend.model, "batch") as calls:
        traces = engine._generate_batch_ids(inputs, limit)
    record(limit=limit, prompts=[ids for ids, _ in inputs],
           single_ids=[t.new_ids for t in singles], batch_ids=[t.new_ids for t in traces],
           stops=[t.stop_reason for t in traces], shapes=[c["mask_shape"] for c in calls],
           valid_lengths=[[sum(row) for row in c["mask"]] for c in calls])
    for step in range(limit):
        for row, (single, batch) in enumerate(zip(singles, traces)):
            expected = single.new_ids[step] if step < len(single.new_ids) else None
            actual = batch.new_ids[step] if step < len(batch.new_ids) else None
            if actual != expected:
                diagnostic = dict(request=row, step=step + 1, prefix=inputs[row][0] + single.new_ids[:step],
                                  single_token=expected, batch_token=actual)
                record(first_difference=diagnostic)
                raise AssertionError(diagnostic)
    assert [t.stop_reason for t in singles] == [t.stop_reason for t in traces]
    assert len(calls) == max(len(t.new_ids) for t in singles)
    width = max(len(ids) for ids, _ in inputs)
    for step, call in enumerate(calls):
        assert call["mask_shape"] == [len(inputs), width + step], call
        for row, (ids, _) in enumerate(inputs):
            n = len(ids)
            generated = singles[row].new_ids
            live = step < len(generated)
            assert len(call["ids"][row]) == (width if step == 0 else 1), call
            if live:
                assert sum(call["mask"][row]) == n + step, call
                assert call["mask"][row] == [0] * (width - n) + [1] * (n + step), call
                if step == 0:
                    assert call["ids"][row][-n:] == ids, call
                    assert call["positions"][row][-n:] == list(range(n)), call
                else:
                    assert call["ids"][row] == [generated[step - 1]], call
                    assert call["positions"][row] == [n + step - 1], call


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
    if args.compare_batch:
        short = backend.encode("The first eight")
        if len(short[0]) >= len(ids):
            raise ValueError("batch comparison requires a longer second prompt")
        for limit in (1, 8):
            with stage(f"fixed_batch_{limit}"):
                compare_fixed_batch(engine, [short, (ids, mask)], limit)
    if args.compare_schedule or args.compare_pages:
        from experiments.compare_schedule import compare_schedule
        with stage("continuous_batch"):
            continuous = compare_schedule(engine)
        if args.compare_pages:
            with stage("paged_schedule"):
                paged = compare_schedule(engine, paged=True)
                assert paged == continuous, (paged, continuous)
    if args.compare_stream:
        from experiments.compare_stream import compare_stream
        with stage("stream_cancel_reuse"):
            compare_stream(engine)
    if args.compare_service:
        from experiments.benchmark_service import benchmark
        benchmark(engine)
    if args.compare_cache:
        if len(ids) < 3:
            raise ValueError("the three-token comparison needs at least three prompt tokens")
        failures = []
        if model.config.model_type == "qwen3_5_moe":
            with stage("gdn_output_and_state"):
                check_qwen_gdn(model)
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
    parser.add_argument("--compare-batch", action="store_true")
    parser.add_argument("--compare-schedule", action="store_true")
    parser.add_argument("--compare-pages", action="store_true")
    parser.add_argument("--compare-stream", action="store_true")
    parser.add_argument("--compare-service", action="store_true")
    run(parser.parse_args())
