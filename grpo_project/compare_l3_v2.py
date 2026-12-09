"""Сравнение base / v1 / v2 на eval Ур.3 (ДЗ GRPO, decider 6.12)."""
import json

def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

base = load("logs/eval_baseline_topics.jsonl")
v1 = load("logs/eval_trained_l3.jsonl")
v2 = load("logs/eval_trained_l3_v2.jsonl")

KEYS = ["reward", "topic", "rhythm", "rhyme", "coh", "div", "rep", "fmt", "n_lines"]

def means(rows):
    out = {}
    for k in KEYS:
        vals = [r["comps"][k] for r in rows if k in r["comps"]]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out

def table(label, rows):
    m = means(rows)
    print(f"{label} (n={len(rows):3d}): " + " ".join(
        f"{k}={m[k]:.3f}" for k in KEYS if k in m))

print("=== ПОЛНЫЕ ===")
table("base", base)
table("v1  ", v1)
table("v2  ", v2)
print("=== ПЕРВЫЕ 25 ТЕМ (честно против базы) ===")
table("base", base[:25])
table("v1  ", v1[:25])
table("v2  ", v2[:25])

m2 = means(v2)
ok = (m2.get("div", 0.0) >= 0.35 and m2.get("reward", 0.0) >= 0.68
      and m2.get("rhyme", 0.0) >= 0.35)
print(f"CRITERION: div={m2.get('div', 0):.3f}>=0.35 AND reward={m2.get('reward', 0):.3f}>=0.68 "
      f"AND rhyme={m2.get('rhyme', 0):.3f}>=0.35 ->", "PASS (ставим v2)" if ok else "FAIL (остаётся v1)")

# лучшие стихи v2: максимальный reward при rep=1.0
cand = [r for r in v2 if r["comps"].get("rep", 1.0) == 1.0]
if not cand:  # запас: берём максимум (rep, reward)
    cand = sorted(v2, key=lambda r: (r["comps"].get("rep", 0), r["comps"]["reward"]), reverse=True)[:2]
else:
    cand.sort(key=lambda r: r["comps"]["reward"], reverse=True)
for r in cand[:2]:
    c = r["comps"]
    print(f"--- topic: {r['topic']} | reward={c['reward']:.3f} rep={c.get('rep', float('nan')):.2f} "
          f"rhyme={c.get('rhyme', float('nan')):.2f} rhythm={c.get('rhythm', float('nan')):.2f}")
    print(r["poem"])
