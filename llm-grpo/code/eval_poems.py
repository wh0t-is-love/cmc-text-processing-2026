# -*- coding: utf-8 -*-
"""Оценка модели на тестовых темах: генерация + все компоненты reward.

Один и тот же скрипт для base и trained (адаптер LoRA), чтобы сравнение
было честным. Выход: jsonl с темой, стихом и компонентами + сводка в stdout.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import build_prompt, extract_poem
from reward import PoemReward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="путь к LoRA-адаптеру")
    ap.add_argument("--topics", default="data/test_topics.jsonl")
    ap.add_argument("--train-topics", default="data/train_topics.jsonl",
                    help="пул тем для негативов контрастивной темы")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=1, help="генераций на тему")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rows = [json.loads(l) for l in open(args.topics, encoding="utf-8")][:args.n]
    out_path = args.out or f"logs/eval_{args.tag}.jsonl"

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print("adapter:", args.adapter)
    model.eval()

    pool = [json.loads(l)["topic"] for l in open(args.train_topics, encoding="utf-8")]
    rw = PoemReward(pool, log_path=None, num_generations=args.k)

    gen_kwargs = dict(
        do_sample=True, temperature=args.temperature, top_p=args.top_p,
        max_new_tokens=args.max_new, pad_token_id=tok.eos_token_id,
    )

    results = []
    t0 = time.time()
    for i, row in enumerate(rows):
        topic = row["topic"]
        prompt = row.get("prompt") or build_prompt(topic)
        texts = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        enc = tok([texts] * args.k, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        comps = [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                 for o in out]
        poems = [extract_poem(c) for c in comps]
        r = rw(poems, topic=topic)
        for i, p in enumerate(poems):
            d = dict(rw.last_details[i])
            results.append({"topic_name": topic, "poem": p, **d})
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(rows)}] mean reward "
                  f"{sum(x['reward'] for x in results)/len(results):.3f}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    keys = ["reward", "topic", "topic_e5", "topic_lex", "coh", "meter", "rhyme",
            "rhyme_gated", "sense", "sense_raw", "flu", "div", "fmt", "real",
            "n_lines"]
    agg = {k: round(sum(r[k] for r in results) / len(results), 4) for k in keys}
    agg["n"] = len(results)
    agg["tag"] = args.tag
    agg["model"] = args.model
    agg["adapter"] = args.adapter
    agg["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(agg, open(out_path.replace(".jsonl", "_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps(agg, ensure_ascii=False))


if __name__ == "__main__":
    main()
