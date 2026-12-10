# -*- coding: utf-8 -*-
import json
import time

if __name__ == "__main__":
    from reward import Accentuator
    quats = [json.loads(l)["text"] for l in open("data/quatrains.jsonl", encoding="utf-8")][:150]
    lines = [ln for q in quats for ln in q.splitlines() if ln.strip()]
    print("unique lines:", len(lines), flush=True)
    t0 = time.time()
    a = Accentuator(workers=8)
    a.warmup()
    print("warmup:", round(time.time() - t0, 1), "s", flush=True)
    t0 = time.time()
    out = a.map_lines(lines)
    print("cold %d lines: %.1f s (%.1f lines/s)" % (len(lines), time.time() - t0, len(lines) / (time.time() - t0)), flush=True)
    t0 = time.time()
    out = a.map_lines(lines)
    print("warm: %.2f s" % (time.time() - t0), flush=True)
    print("sample:", out[0])
