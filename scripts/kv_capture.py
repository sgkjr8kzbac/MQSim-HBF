"""Capture post-RoPE K, V and queries of a Hugging Face decoder on one long text.

Usage:
    python3 scripts/kv_capture.py --model Qwen/Qwen2.5-1.5B --parquet pg19-test.parquet \
        --context 8192 --output kv.npz [--book 0] [--decode 16] [--cal-stride 32] [--dtype float32]

Needs torch, transformers, numpy and pyarrow (not part of the simulator's requirements). Works for
models whose attention calls a module-level ``apply_rotary_pos_emb`` (Llama, Qwen2, Mistral).

The output npz holds, for the first ``--context`` tokens of the text:
    K, V  [layers, kv_heads, context, head_dim]  post-RoPE keys and values (float16)
    Qc    [layers, q_heads, context / cal_stride, head_dim]  prefill queries, for calibration
    Qd    [layers, q_heads, decode, head_dim]  queries of the next ``--decode`` tokens (teacher
          forcing), for evaluation; they attend to the context plus themselves
    title, nll  the text's title and the mean next-token loss over the decode tokens
Query head j uses KV head j // (q_heads / kv_heads) (the ``repeat_kv`` convention).
``scripts/kv_selection_study.py`` reads this file.
"""
from __future__ import annotations

import argparse
import importlib
import time

import numpy as np


def load_text(args, need_chars):
    import pyarrow.parquet as pq
    table = pq.read_table(args.parquet).to_pydict()
    books = [(t, x) for t, x in zip(table[args.title_column], table[args.text_column]) if len(x) > need_chars]
    if args.book >= len(books):
        raise SystemExit(f"only {len(books)} texts are longer than {need_chars} characters")
    return books[args.book]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model id or local path")
    parser.add_argument("--parquet", required=True, help="parquet file with one text per row (e.g. PG-19 test)")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--title-column", default="short_book_title")
    parser.add_argument("--book", type=int, default=0, help="index among texts long enough for the context")
    parser.add_argument("--skip-chars", type=int, default=5000, help="characters skipped at the start (headers)")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--decode", type=int, default=16)
    parser.add_argument("--cal-stride", type=int, default=32)
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    n, m = args.context, args.decode
    title, text = load_text(args, args.skip_chars + 14 * (n + m))
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(text[args.skip_chars:args.skip_chars + 14 * (n + m)], return_tensors="pt").input_ids[:, :n + m]
    if ids.shape[1] < n + m:
        raise SystemExit(f"text too short: {ids.shape[1]} tokens")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="sdpa").to(device).eval()
    layers = model.config.num_hidden_layers
    module = importlib.import_module(type(model.model.layers[0].self_attn).__module__)
    original = module.apply_rotary_pos_emb
    state = {"decode": False, "calls": 0}
    cal_q, dec_q = [None] * layers, [[] for _ in range(layers)]

    def patched(q, k, cos, sin, *rest, **kwargs):
        q_embed, k_embed = original(q, k, cos, sin, *rest, **kwargs)
        layer = state["calls"] % layers
        state["calls"] += 1
        if state["decode"]:
            dec_q[layer].append(q_embed[0, :, -1].float().cpu().numpy())
        else:
            cal_q[layer] = q_embed[0, :, ::args.cal_stride].float().cpu().numpy()
        return q_embed, k_embed

    module.apply_rotary_pos_emb = patched
    start = time.time()
    ids = ids.to(device)
    with torch.no_grad():
        out = model(ids[:, :n], use_cache=True, logits_to_keep=1)
        cache, logits = out.past_key_values, out.logits[0, -1]
        print(f"{title}: prefill {n} tokens in {time.time() - start:.0f} s", flush=True)
        state["decode"] = True
        nll = []
        for t in range(m):
            nll.append(float(torch.nn.functional.cross_entropy(logits[None].float(), ids[0, n + t][None])))
            out = model(ids[:, n + t:n + t + 1], past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1]
    module.apply_rotary_pos_emb = original

    def cached(layer, name):
        if hasattr(cache, "layers"):                      # transformers >= 4.56
            tensor = getattr(cache.layers[layer], name)
        else:                                             # older DynamicCache
            tensor = (cache.key_cache if name == "keys" else cache.value_cache)[layer]
        return tensor[0, :, :n].to(torch.float16).cpu().numpy()

    np.savez(args.output,
             K=np.stack([cached(l, "keys") for l in range(layers)]),
             V=np.stack([cached(l, "values") for l in range(layers)]),
             Qd=np.stack([np.stack(dec_q[l], axis=1) for l in range(layers)]).astype(np.float32),
             Qc=np.stack(cal_q).astype(np.float32), title=title, nll=np.mean(nll))
    print(f"saved {args.output}: total {time.time() - start:.0f} s, decode mean NLL {np.mean(nll):.3f}")


if __name__ == "__main__":
    main()
