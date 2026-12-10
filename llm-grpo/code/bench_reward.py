# -*- coding: utf-8 -*-
import json, time

if __name__ == "__main__":
    from reward import PoemReward
    topics = [json.loads(l)["topic"] for l in open("data/train_topics.jsonl", encoding="utf-8")]
    t0 = time.time()
    rw = PoemReward(topics, log_path=None, num_generations=16)
    print("init:", round(time.time() - t0, 1), "s", flush=True)
    t0 = time.time(); rw.accent.warmup(); print("accent warmup:", round(time.time()-t0, 1), "s", flush=True)
    base = "Горит маяк во мгле ночной,\nЧтоб каждый шёл за ним домой.\nА волны бьются о причал,\nКак будто кто-то их качал."
    # уникальные строки для честного холодного замера: меняем по слову
    subs = ["маяк", "свет", "дом", "ветер", "сон", "порт", "крик", "путь"]
    poems = []
    for i in range(64):
        lns = base.splitlines()
        w = subs[i % len(subs)]
        lns[0] = lns[0].replace("маяк", w) if i else lns[0]
        poems.append("\n".join(lns) if i else base)
    t0 = time.time()
    r = rw(poems, topic="маяк и надежда")
    print("batch64 cold(unique lines):", round(time.time() - t0, 2), "s, mean reward:", round(sum(r) / len(r), 3), flush=True)
    t0 = time.time()
    r = rw(poems, topic="маяк и надежда")
    print("batch64 warm(cache):", round(time.time() - t0, 2), "s", flush=True)
