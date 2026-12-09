# -*- coding: utf-8 -*-
"""Оценка модели на темах: метрики до/после GRPO (Уровень 3) + примеры.

Примеры:
  ./venv/bin/python -I eval_poem_topics.py --tag baseline_topics --n 25   # до обучения
  ./venv/bin/python -I eval_poem_topics.py --adapter checkpoints_topics/final --tag trained
"""

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poem_text

KEYS = ("reward", "topic", "rhythm", "rhyme", "coh", "div", "fmt", "n_lines")


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new, temperature, batch_size=8):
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
    ap.add_argument("--data", default="data/test_topics.jsonl")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=160)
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

    topics = [r["topic"] for r in rows]
    # каждая генерация — своя «группа»: разнообразие внутри самого стиха
    comps = poem_text.analyze_batch(poems, topics)

    results = []
    for r, poem, c in zip(rows, poems, comps):
        results.append({"topic": r["topic"], "poem": poem, "comps": c})

    tag = args.tag or (args.adapter or "baseline")
    out = args.out or f"logs/eval_{tag}.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n=== {tag}: {len(results)} стихов -> {out}")
    for k in KEYS:
        vals = [r["comps"][k] for r in results if isinstance(r["comps"].get(k), (int, float))]
        print(f"  {k:10s} {sum(vals) / max(len(vals), 1):.3f}")

    print("\nПримеры:")
    for r in results[:4]:
        print("-" * 40)
        print("тема:", r["topic"])
        print(r["poem"].strip())
        c = r["comps"]
        print(f"reward={c['reward']} ритм={c['rhythm']:.2f} рифма={c['rhyme']:.2f} "
              f"тема={c['topic']:.2f} связн={c['coh']:.2f} строк={c['n_lines']}")


if __name__ == "__main__":
    main()
