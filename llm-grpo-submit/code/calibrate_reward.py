# -*- coding: utf-8 -*-
"""Калибровка reward по корпусу классики.

1) Перплексия судейской LM (Qwen2.5-0.5B base) на строфах классиков:
   сохраняем квантили log-ppl -> границы fluency.
2) Контрастивная шкала e5: на парах (тема, стих на эту тему) из корпуса
   (тема = keyword строфы) и (та же тема, чужие стихи) подбираем k, чтобы
   связанные пары давали ~0.8-0.9, чужие ~0.1-0.3.
Выход: data/reward_calibration.json
"""
import json
import math
import random
import sys

import torch

random.seed(42)


def most_common_word(text):
    import re
    from collections import Counter
    from prompts import words_of
    ws = [w.lower() for w in words_of(text) if len(w) >= 5]
    return Counter(ws).most_common(1)[0][0] if ws else None


def main():
    from reward import Embedder, FluencyJudge, bigrams, LLMJudge
    import prompts

    quats = [json.loads(l) for l in open("data/quatrains.jsonl", encoding="utf-8")]
    print("quatrains:", len(quats))
    sample = random.sample(quats, min(400, len(quats)))

    judge = FluencyJudge()
    lps = judge.log_ppl([q["text"] for q in sample])
    lps.sort()
    def q(p):
        return lps[min(len(lps) - 1, int(p * len(lps)))]
    ppl_q25, ppl_q50, ppl_q90 = q(0.25), q(0.50), q(0.90)
    print("log-ppl corpus: q25=%.3f q50=%.3f q90=%.3f" % (ppl_q25, ppl_q50, ppl_q90))

    # контрастивная шкала: тема = частотное слово строфы
    emb = Embedder()
    topics = [most_common_word(qt["text"]) for qt in sample]
    ok = [(t, qt["text"]) for t, qt in zip(topics, sample) if t]
    rel_texts = [t for t, _ in ok][:200]
    rel_topics = [t for t, _ in ok][:200]
    # чужие: та же тема против других строф
    other_texts = [qt["text"] for qt in random.sample(quats, 200)]
    other_topics = [random.choice(rel_topics) for _ in other_texts]

    Q = emb.embed(rel_topics, prefix="query: ")
    P = emb.embed(rel_texts, prefix="passage: ")
    O = emb.embed(other_texts, prefix="passage: ")
    OQ = emb.embed(other_topics, prefix="query: ")
    cos_rel = (P * Q).sum(1)
    base_rel = torch.stack([(q @ O[j]).mean() for j, q in enumerate(Q[:50])])
    # грубо: база по чужим темам
    cos_other = (O * OQ).sum(1)
    neg_cos = (Q[:50] @ O[:50].T)
    print("cos related mean %.4f, unrelated mean %.4f" %
          (cos_rel.mean(), cos_other.mean()))
    # хотим: contrast>0.04 -> score>0.85; contrast<=0 -> score<=0.4
    # score = clamp(0.5 + k*contrast): 0.5+k*0.04=0.85 -> k=8.75
    k = 9.0

    # финальная проверка: ручные пары
    manual = [
        ("маяк", "Горит маяк во мгле ночной,\nЧтоб каждый шёл за ним домой.\nА волны бьются о причал,\nКак будто кто-то их качал."),
        ("зима", "Нивы сжаты, рощи голы,\nОт воды туман и сырость.\nКолесом за сини горы\nСолнце тихое скатилось."),
        ("маяк", "Нивы сжаты, рощи голы,\nОт воды туман и сырость.\nКолесом за сини горы\nСолнце тихое скатилось."),
    ]
    calib = {
        "ppl_q25": round(ppl_q25, 4), "ppl_q50": round(ppl_q50, 4),
        "ppl_q90": round(ppl_q90, 4), "contrast_k": k,
        "n_quats": len(quats), "n_sample": len(sample),
    }
    # --- калибровка LLM-судьи: классика vs коллапснувший «салат» 0.5B
    from reward import LLMJudge
    judge = LLMJudge()
    quats_s = random.sample(quats, 60)
    quats_txt = [q["text"] for q in quats_s]
    j_good = judge.score([most_common_word(t) or "стихи" for t in quats_txt], quats_txt)
    salads = []
    try:
        for l in open("logs/eval_trained_05b.jsonl", encoding="utf-8"):
            r = json.loads(l)
            salads.append((r.get("topic_name") or "тема", r["poem"]))
    except FileNotFoundError:
        pass
    garbage = [("мусор", "ыыы ыы ыыы ыы\nааа аа ааа аа\nооо оо ооо оо\nууу уу ууу уу"),
               ("мусор", "Луна и весна,\nВокруг и сердца.\nОгонь и луна,\nЗима и весна.")]
    salads += garbage
    j_bad = judge.score([t for t, _ in salads], [p for _, p in salads])
    import statistics
    lo = statistics.mean(j_bad)
    hi = statistics.mean(j_good)
    calib["judge_lo"] = round(lo, 4)
    calib["judge_hi"] = round(hi, 4)
    print("LLM-judge: corpus %.3f, salads/garbage %.3f" % (hi, lo))
    print("  judge классика:", [round(x, 2) for x in j_good[:5]])
    print("  judge салаты:", [round(x, 2) for x in j_bad[:5]])

    json.dump(calib, open("data/reward_calibration.json", "w"), ensure_ascii=False, indent=1)
    print("calibration:", calib)
    for t, txt in manual:
        tq = emb.embed([t], prefix="query: ")
        tp = emb.embed([txt], prefix="passage: ")
        c = float((tq * tp).sum())
        b = float((tq @ Q[:100].T).mean())
        print(f"manual topic={t!r} contrast={c - b:+.4f} score={max(0, min(1, 0.5 + k * (c - b))):.3f}")


def most_common_word(text):
    import re
    from collections import Counter
    from reward import words_of
    ws = [w.lower() for w in words_of(text)]
    ws = [w for w in ws if len(w) >= 5]
    if not ws:
        return None
    return Counter(ws).most_common(1)[0][0]


if __name__ == "__main__":
    main()
