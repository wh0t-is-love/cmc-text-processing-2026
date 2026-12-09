# -*- coding: utf-8 -*-
"""Оценка модели на тестовом множестве: метрики до/после GRPO + примеры стихов.

Примеры:
  ./venv/bin/python -I eval_poems.py --tag baseline                  # до обучения
  ./venv/bin/python -I eval_poems.py --adapter checkpoints/final    # после
"""

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from num_poetry import analyze


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new, temperature, batch_size=16):
    model.eval()
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                 for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(
            **enc, max_new_tokens=max_new, do_sample=temperature > 0,
            temperature=max(temperature, 1e-5), top_p=0.9,
            pad_token_id=tok.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA-адаптер (иначе чистая база)")
    ap.add_argument("--data", default="data/test_prompts.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="куда сохранить jsonl")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    torch.manual_seed(args.seed)

    rows = [json.loads(l) for l in open(args.data)][: args.n]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cpu")

    prompts = [r["prompt"] for r in rows]
    poems = generate_batch(model, tok, prompts, args.max_new, args.temperature, args.batch)

    results, means = [], {}
    for r, poem in zip(rows, poems):
        comps = analyze(poem, r["numbers"])
        results.append({"numbers": r["numbers"], "poem": poem, "comps": comps})
        for k, v in comps.items():
            means.setdefault(k, []).append(v)

    tag = args.tag or (args.adapter or "baseline")
    out = args.out or f"logs/eval_{tag}.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n=== {tag}: {len(results)} стихов -> {out}")
    for k in ("reward", "cov", "rhythm", "rhyme", "line_len", "diversity"):
        vals = [v for v in means.get(k, []) if isinstance(v, (int, float))]
        print(f"  {k:10s} {sum(vals) / max(len(vals), 1):.3f}")

    print("\nПримеры:")
    for r in results[:3]:
        print("-" * 40)
        print("числа:", ", ".join(map(str, r["numbers"])))
        print(r["poem"].strip())
        print("reward:", r["comps"]["reward"])


if __name__ == "__main__":
    main()
