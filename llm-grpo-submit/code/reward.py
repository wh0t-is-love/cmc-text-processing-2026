# -*- coding: utf-8 -*-
"""Функция вознаграждения для Уровня 3 (стихи на заданную тему). Дизайн v3.2.

Компоненты (каждая в [0,1]):
  topic      — контрастивная близость «тема ↔ стих» (multilingual-e5-base):
               cos(тема, стих) минус средний cos(тема, случайные чужие темы).
  coherence  — устойчивость темы по строкам: худшая половина строк по
               контрастивному косинусу к теме.
  meter      — силлабо-тоника: ruaccent ставит ударения, каждая строка
               подгоняется к ямбу/хорею/дактилю/амфибрахию/анапесту
               (2..6 стоп, пиррихии разрешены), размер общий на стих.
  rhyme      — фонетические ключи окончаний (от последнего ударного гласного,
               с оглушением согласных), схемы AABB/ABAB/ABBA,
               богатая/точная/ассонансная рифма; умножается на (0.3+0.7*meter)
               — «рифма без ритма не окупается».
  fluency    — перплексия стиха под фиксированной судейской LM
               (Qwen2.5-0.5B base); калибровка по корпусу классики.
  sense      — LLM-as-judge (Qwen2.5-3B-Instruct): ожидание оценки 0..9
               за грамматичность/связность/осмысленность; калибровка
               по классике и коллапсам 0.5B.
  diversity  — непохожесть внутри GRPO-группы (Жаккар биграмм) плюс
               антишаблонность относительно примера из промпта.
  format     — 4..8 строк, кириллица, длина строк, без повторов строк/слов.

Итог: взвешенная сумма + жёсткие гейты (не-стих → резкое обнуление).
Все компоненты логируются в jsonl для анализа динамики обучения.
"""
import json
import math
import os
import re
import time
import unicodedata

import threading
import torch

VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
CONS_DEVOICE = str.maketrans("бвгдджз", "пфкттшс")
EXAMPLE_BIGRAMS = None  # антишаблон к примеру из промпта


# ---------------------------------------------------------------- тексты ----
def extract_lines(text: str):
    t = unicodedata.normalize("NFC", text or "")
    lines = []
    for raw in t.splitlines():
        ln = raw.strip().strip("*").strip()
        ln = re.sub(r"^\d+[.)]\s*", "", ln)
        ln = ln.strip('"“”').strip()
        if ln:
            lines.append(ln)
    return lines


def words_of(line: str):
    return re.findall(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*", line)


def cyr_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "CYRILLIC" in unicodedata.name(c, ""))
    return cyr / len(letters)


# ----------------------------------------------------------------- метр ----
METERS = ("iamb", "trochee", "dactyl", "amphibrach", "anapest")
WORD_RE = re.compile(r"[а-яёА-ЯЁ+]+(?:-[а-яёА-ЯЁ+]+)*")


def is_strong(meter: str, pos: int) -> bool:
    """Сильная доля в 1-индексации."""
    if meter == "iamb":
        return pos % 2 == 0
    if meter == "trochee":
        return pos % 2 == 1
    if meter == "dactyl":
        return pos % 3 == 1
    if meter == "amphibrach":
        return pos % 3 == 2
    return pos % 3 == 0


def line_profile(line_acc: str):
    """(n_syll, известные ударения 1-инд). Монослоги свободны в метре.
    ruaccent ставит '+' НЕПОСРЕДСТВЕННО ПЕРЕД ударной гласной
    ("гор+ит" = горИт, "ночн+ой" = ночнОй); 'ё' всегда ударная."""
    n, stresses = 0, []
    for w in WORD_RE.findall(line_acc):
        core = w.replace("+", "")
        k = sum(1 for c in core if c in VOWELS)
        if k == 0:
            continue
        base = n
        n += k
        if k == 1:
            continue  # монослог: в метре свободен
        if "+" in w:
            pl = w.index("+")
            if pl + 1 < len(w) and w[pl + 1] in VOWELS:
                p = sum(1 for c in core[:pl] if c in VOWELS) + 1  # 1..k
                stresses.append(base + p)
        elif "ё" in core:
            p = sum(1 for c in core[:core.index("ё")] if c in VOWELS) + 1
            stresses.append(base + p)
    return n, stresses


def line_meter_score(n: int, stresses, meter: str):
    """precision^2 * span-recall * штраф за длинные пробои * слабое свидетельство.
    Пиррихии (пропуски сильных долей) допустимы, особенно по краям строки."""
    if not stresses or n < 4:
        return 0.0
    hits = [s for s in stresses if is_strong(meter, s)]
    if not hits:
        return 0.0
    precision = len(hits) / len(stresses)
    first, last = min(hits), max(hits)
    expected = sum(1 for p in range(first, last + 1) if is_strong(meter, p))
    recall = len(hits) / max(1, expected)
    idx = [sum(1 for p in range(1, h + 1) if is_strong(meter, p)) for h in hits]
    gaps = [b - a for a, b in zip(idx, idx[1:])]
    long_gap_mult = 0.75 ** sum(max(0, g - 2) for g in gaps)
    weak_mult = min(1.0, len(stresses) / 2)
    return precision ** 2 * (0.4 + 0.6 * recall) * long_gap_mult * weak_mult


def poem_meter(lines_acc):
    """Лучший общий метр: максимум среднего по строкам (единый размер на стих)
    + бонус за ровность слогов. -> (score, meter)"""
    profs = [line_profile(ln) for ln in lines_acc]
    if not profs or sum(n for n, _ in profs) == 0:
        return 0.0, None
    best, best_m = 0.0, None
    for met in METERS:
        v = sum(line_meter_score(n, st, met) for n, st in profs) / len(profs)
        if v > best:
            best, best_m = v, met
    ns = [n for n, _ in profs]
    mean = sum(ns) / len(ns)
    var = sum((x - mean) ** 2 for x in ns) / len(ns)
    even = max(0.0, 1.0 - math.sqrt(var) / max(4.0, mean))
    even = even if best > 0.2 else 0.0
    return min(1.0, 0.85 * best + 0.15 * even), best_m


# ---------------------------------------------------------------- рифма ----
CONS_DEVOICE = str.maketrans("бвгдджз", "пфкттшс")


def phonetic_key(line: str):
    """Ключ окончания последнего слова: от последней ударной гласной до конца
    ('+' после гласной; ё -> ударение и 'о' в ключе; оглушение согласных).
    Возвращает (ending, support, слово) — слово нужно для штрафа тавтологии."""
    words = WORD_RE.findall(line)
    if not words:
        return None, None, None
    w = words[-1]
    core = w.replace("+", "")
    vowels = [i for i, ch in enumerate(core) if ch in VOWELS]
    if not vowels:
        return None, None, None
    if "ё" in core:
        stressed = core.index("ё")
    elif "+" in w and w.index("+") + 1 < len(w) and w[w.index("+") + 1] in VOWELS:
        pl = w.index("+")
        before = sum(1 for c in core[:pl] if c in VOWELS) + 1  # 1..k
        stressed = vowels[before - 1] if before <= len(vowels) else vowels[-1]
    else:
        stressed = vowels[-1]  # неизвестно -> последняя гласная
    ending = core[stressed:].lower()
    ending = ending.translate(CONS_DEVOICE).replace("ё", "о")
    ending = ending.replace("ь", "").replace("ъ", "")
    support = core[stressed - 1].lower() if stressed > 0 else "#"
    if support in "аеёиоуыэюя":
        support = "#"
    return ending, support, core.lower()


_MORPH = None


def _lemma(w):
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer()
    try:
        return _MORPH.parse(w)[0].normal_form
    except Exception:
        return w


def pair_rhyme(k1, s1, k2, s2, w1=None, w2=None):
    """Богатая (с опорным) 1.0, точная 0.85, ассонанс 0.5-0.85, нет 0.
    Тавтология (одно слово или одна лемма) = 0: «звезд/звезд», «луна/луне»."""
    if not k1 or not k2:
        return 0.0
    if w1 and w2:
        if w1 == w2 or _lemma(w1) == _lemma(w2):
            return 0.0
    if k1 == k2:
        if w1 and w2:
            global _MORPH
            if _MORPH is None:
                import pymorphy3
                _MORPH = pymorphy3.MorphAnalyzer()
            t1 = _MORPH.parse(w1)[0].tag
            t2 = _MORPH.parse(w2)[0].tag
            if t1.POS == "VERB" and t2.POS == "VERB":
                return 0.45  # грамматическая рифма глаголов — слабая
            if t1.POS == t2.POS and t1.POS == "NOUN" and t1.case == t2.case and t1.number == t2.number:
                return 0.7   # одинаковые падежи/числа существительных
        return 1.0 if s1 == s2 else 0.85
    v1 = "".join(c for c in k1 if c in VOWELS or c == "й")
    v2 = "".join(c for c in k2 if c in VOWELS or c == "й")
    if v1 == v2 and len(v1) >= 1:
        c1 = set(k1) - set(v1)
        c2 = set(k2) - set(v2)
        return 0.55 + 0.15 * min(len(c1 & c2), 2)
    return 0.0


def rhyme_score(lines):
    """Лучший из AABB/ABAB/ABBA по строфам по 4 строки (тавтология = 0)."""
    keys = [phonetic_key(ln) for ln in lines]
    n = len(keys)
    if n < 4:
        return 0.0, None
    quads = [keys[i:i + 4] for i in range(0, n - n % 4, 4)]
    tail = keys[n - n % 4:]
    tail_pairs = [(i, i + 1) for i in range(0, len(tail) - 1, 2)]
    schemes = {"AABB": [(0, 1), (2, 3)], "ABAB": [(0, 2), (1, 3)], "ABBA": [(0, 3), (1, 2)]}
    best_name, best = None, -1.0
    for name, pairs in schemes.items():
        tot = []
        for q in quads:
            tot += [pair_rhyme(q[i][0], q[i][1], q[j][0], q[j][1], q[i][2], q[j][2])
                    for i, j in pairs]
        tot += [pair_rhyme(tail[i][0], tail[i][1], tail[j][0], tail[j][1],
                           tail[i][2], tail[j][2]) for i, j in tail_pairs]
        if not tot:
            continue
        m = sum(tot) / len(tot)
        if m > best:
            best, best_name = m, name
    return max(0.0, best), best_name


# --------------------------------------------------------------- эмбеддер ---
class Embedder:
    """e5-base на GPU: контрастивная близость тема/строки/стих."""

    def __init__(self, model_name="intfloat/multilingual-e5-base", device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, texts, prefix="passage: ", batch=64):
        vecs = []
        for i in range(0, len(texts), batch):
            chunk = [prefix + t for t in texts[i:i + batch]]
            b = self.tok(chunk, padding=True, truncation=True, max_length=192,
                         return_tensors="pt").to(self.device)
            out = self.model(**b).last_hidden_state
            mask = b["attention_mask"].unsqueeze(-1).to(torch.float16)
            v = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            vecs.append(torch.nn.functional.normalize(v.float(), dim=1).cpu())
        return torch.cat(vecs)


# --------------------------------------------------------------- судья LM ---
class FluencyJudge:
    """Перплексия стиха под фиксированной маленькой LM (Qwen2.5-0.5B base)."""

    def __init__(self, model_name="Qwen/Qwen2.5-0.5B", device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    @torch.no_grad()
    def log_ppl(self, texts, batch=32):
        res = []
        for i in range(0, len(texts), batch):
            chunk = [t + "\n" for t in texts[i:i + batch]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True,
                           max_length=256).to(self.device)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            out = self.model(**enc).logits
            logp = torch.log_softmax(out[:, :-1].float(), dim=-1)
            tgt = ids[:, 1:]
            m = mask[:, 1:].bool()
            ll = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            ll = ll * m
            ntok = m.sum(-1).clamp(min=1)
            res += list((-ll.sum(-1) / ntok).cpu().tolist())
        return res


# ------------------------------------------------------------- LLM-судья ---
class LLMJudge:
    """LLM-as-judge (GenRM): грамматичность/осмысленность стиха за один форвард.

    Судья (Qwen2.5-3B-Instruct, заморожен) оценивает стих по шкале 0..9 —
    ожидание цифры по софтмаксу над токенами цифр. Ловит именно то, чего не
    видят PPL и e5: «Журавль ... телеграмму глядит» — рифма есть, смысла нет.
    """

    SYSTEM = ("Ты строгий редактор стихов. Оцени стихотворение одним числом от 0 до 9: "
              "насколько строки грамматически правильны, связны и осмысленны на русском языке. "
              "9 — безупречный связный текст; 4–5 — местами бессвязно или не по-русски; "
              "0–1 — бессмыслица, несогласованные слова. Ответь только числом.")

    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct", device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # LEFT-padding: иначе logits[:, -1] берётся с pad-токена
        self.tok.padding_side = "left"
        self.digit_ids = [self.tok.encode(str(i), add_special_tokens=False)[0]
                          for i in range(10)]

    @torch.no_grad()
    def score(self, topics, poems, batch=24):
        prompts = []
        for t, p in zip(topics, poems):
            msgs = [{"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": f"Тема: «{t}».\n\n{p}"}]
            prompts.append(self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True))
        out = []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=448).to(self.device)
            logits = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)[:, self.digit_ids]
            probs = torch.softmax(lp, dim=-1)
            exp = (probs * torch.arange(10, device=probs.device)).sum(-1) / 9.0
            out += exp.cpu().tolist()
        return out


# ------------------------------------------------------------ акцентуатор ---
from ruaccent_fix import patch_ruaccent_onnx as _patch_ruaccent_onnx


class Accentuator:
    """ruaccent в ThreadPool с кэшем по строкам.

    Один стих ~0.8 с (CPU: омографная CRF + ONNX по словам); потоки дают
    ~4-6x (numpy/onnx отпускают GIL), кэш строк добивает повторы внутри
    GRPO-группы и между шагами.
    """

    def __init__(self, omograph="medium_poetry", workers=8):
        self.omograph = omograph
        self.workers = workers
        self._local = threading.local()
        self._cache = {}
        self._lock = threading.Lock()
        self._pool = None

    def _get_acc(self):
        if not hasattr(self._local, "acc"):
            import contextlib, io
            with contextlib.redirect_stderr(io.StringIO()):
                _patch_ruaccent_onnx()
                from ruaccent import RUAccent
                acc = RUAccent()
                acc.load(omograph_model_size=self.omograph)
                self._local.acc = acc
        return self._local.acc

    def process_line(self, line: str) -> str:
        line = line.strip()
        if not line:
            return line
        with self._lock:
            if line in self._cache:
                return self._cache[line]
        acc = self._get_acc()
        try:
            out = acc.process_all(line)
        except Exception:
            out = line
        with self._lock:
            if len(self._cache) > 300000:
                self._cache.clear()
            self._cache[line] = out
        return out

    def _pool_exec(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="ruaccent")
        return self._pool

    def warmup(self):
        """Прогрев: постоянные воркеры грузят ruaccent один раз."""
        ex = self._pool_exec()
        list(ex.map(lambda i: self._get_acc(), range(self.workers)))

    def map_lines(self, lines):
        """Акцентуация списка строк параллельно (кэш + постоянный пул)."""
        uniq = list(dict.fromkeys(lines))
        if len(uniq) <= 1 or self.workers <= 1:
            return [self.process_line(ln) for ln in lines]
        ex = self._pool_exec()
        done = dict(zip(uniq, ex.map(self.process_line, uniq)))
        return [done.get(ln, ln) for ln in lines]

    def process(self, text: str) -> str:
        lines = text.splitlines()
        return "\n".join(self.map_lines(lines))


# ------------------------------------------------------------------ reward --
class PoemReward:
    """Собирает все компоненты. Вызывается TRL на батче completions."""

    def __init__(self, topics_pool, log_path=None, device="cuda",
                 num_generations=16, calib_path="data/reward_calibration.json",
                 lm_model="Qwen/Qwen2.5-0.5B", e5_model="intfloat/multilingual-e5-base",
                 with_lm=True, acc_workers=6, weights=None,
                 judge_model="Qwen/Qwen2.5-3B-Instruct", with_judge=True):
        self.device = device
        self.accent = Accentuator(workers=acc_workers or 8)
        self.embedder = Embedder(e5_model, device)
        self.judge = FluencyJudge(lm_model, device) if with_lm else None
        self.llm_judge = None
        if with_judge:
            try:
                self.llm_judge = LLMJudge(judge_model, device)
            except Exception as e:
                print("LLMJudge unavailable:", e)
        self._morph = None
        self.log_path = log_path
        self.num_generations = num_generations
        self.call_n = 0
        self.weights = weights or {}
        self._word_counts = {}   # скользящие частоты лемм (анти-лексический-коллапс)
        self._hot_cap = 25       # слово «горячее», если встречалось >= 25 раз недавно

        calib = {}
        if calib_path and os.path.exists(calib_path):
            calib = json.load(open(calib_path))
        self.ppl_lo = calib.get("ppl_q25", 3.6)
        self.ppl_hi = calib.get("ppl_q90", 4.3)
        self.neg_k = calib.get("contrast_k", 12.0)
        self.judge_lo = calib.get("judge_lo", 0.25)
        self.judge_hi = calib.get("judge_hi", 0.75)

        # негативы для контраста темы: чужие стихи из корпуса (passage-пространство)
        import random
        rng = random.Random(1337)
        neg_poems = []
        qpath = os.path.join(os.path.dirname(calib_path or "data/x"), "quatrains.jsonl")
        if os.path.exists(qpath):
            with open(qpath, encoding="utf-8") as f:
                quats = [json.loads(l)["text"] for l in f]
            neg_poems = rng.sample(quats, min(250, len(quats)))
        self.neg_poem_emb = self.embedder.embed(neg_poems, prefix="passage: ") if neg_poems else None

        global EXAMPLE_BIGRAMS
        if EXAMPLE_BIGRAMS is None:
            from prompts import SYSTEM
            m = re.search(r"Пример на тему «маяк»:\n(.*?)$", SYSTEM, re.S)
            ex = m.group(1) if m else ""
            EXAMPLE_BIGRAMS = bigrams(ex)

    def topic_scores(self, topic, poems, lines_per):
        """Тема: 0.6*e5-контраст (негативы — чужие стихи, не темы!) +
        0.4*лексическое покрытие темы. Связность: худшая половина строк."""
        q = self.embedder.embed([topic], prefix="query: ")
        neg = self.neg_poem_emb                     # (N,) чужие стихи passage:
        base = float((q @ neg.T).mean())
        P = self.embedder.embed(poems, prefix="passage: ")
        contrast = (P @ q.T).squeeze(1) - base
        e5_s = [float(torch.clamp(0.5 + self.neg_k * c, 0, 1)) for c in contrast]
        lex = self.lexical_coverage(topic, poems)
        topic_s = [0.5 * e + 0.5 * lx for e, lx in zip(e5_s, lex)]

        flat, owner = [], []
        for i, lns in enumerate(lines_per):
            for ln in lns:
                flat.append(ln)
                owner.append(i)
        coh_s = [0.0] * len(poems)
        if flat:
            L = self.embedder.embed(flat, prefix="passage: ")
            cl = (L @ q.T).squeeze(1) - base
            coh = [[] for _ in poems]
            for i, c in zip(owner, cl):
                coh[i].append(float(c))
            for i, lst in enumerate(coh):
                if not lst:
                    continue
                lst = sorted(lst)
                worst = lst[: max(1, len(lst) // 2)]
                m = sum(worst) / len(worst)
                coh_s[i] = float(min(1.0, max(0.0, 0.5 + self.neg_k * m)))
        return topic_s, coh_s, e5_s, lex

    def lexical_coverage(self, topic, poems):
        """Доля лемм темы, встречающихся в стихе (pymorphy + корневое совпадение)."""
        t_lems = []
        for w in words_of(topic):
            lw = w.lower()
            if lw in ("и", "или"):
                continue
            pn = self._morph.parse(lw)[0]
            t_lems.append(pn.normal_form if pn.tag.POS in ("NOUN", "ADJF", "ADJS", "VERB", "INFN", "PRTF") else lw)
        t_lems = list(dict.fromkeys(t_lems)) or [topic.lower()]
        out = []
        for p in poems:
            p_lems = set()
            for w in words_of(p):
                pw = self._morph.parse(w.lower())[0].normal_form
                p_lems.add(pw)
            if not p_lems:
                out.append(0.0)
                continue
            hit = 0
            for tl in t_lems:
                stem = tl[: max(4, len(tl) - 2)]
                hit += any(pl == tl or (len(stem) >= 4 and pl.startswith(stem)) for pl in p_lems)
            out.append(hit / len(t_lems))
        return out

    def fluency(self, logppl):
        lo, hi = self.ppl_lo, self.ppl_hi
        if hi <= lo:
            return 0.5
        return max(0.0, min(1.0, (hi - logppl) / (hi - lo)))

    def token_diversity(self, texts):
        """Доля уникальных токенов судьи: зацикленная генерация -> ~0."""
        if self.judge is None:
            return [0.5] * len(texts)
        res = []
        for t in texts:
            ids = self.judge.tok(t, add_special_tokens=False)["input_ids"]
            if not ids:
                res.append(0.0)
                continue
            u = len(set(ids)) / len(ids)
            res.append(max(0.0, min(1.0, (u - 0.45) / 0.35)))
        return res

    def verb_fraction(self, lines_per):
        """Доля строк, содержащих глагол (pymorphy): бессвязный
        «салат» из существительных её почти не имеет."""
        if self._morph is None:
            import pymorphy3
            self._morph = pymorphy3.MorphAnalyzer()
        out = []
        for lns in lines_per:
            if not lns:
                out.append(0.0)
                continue
            cnt = 0
            for ln in lns:
                has = False
                for w in words_of(ln):
                    t = self._morph.parse(w.lower())[0].tag
                    if t.POS in ("VERB", "INFN", "PRTF", "PRTS", "GRND", "VERB"):
                        has = True
                        break
                cnt += has
            out.append(cnt / len(lns))
        return out

    def word_realness(self, poems):
        """Доля настоящих русских слов (pymorphy): ловит «ыыы ыы» и битый текст."""
        if self._morph is None:
            import pymorphy3
            self._morph = pymorphy3.MorphAnalyzer()
        out = []
        for p in poems:
            ws = [w.lower() for w in words_of(p)]
            if not ws:
                out.append(0.0)
                continue
            known = sum(1 for w in ws
                        if self._morph.word_is_known(w)
                        or ("ё" in w and self._morph.word_is_known(w.replace("ё", "е"))))
            out.append(known / len(ws))
        return out

    def meter_scores(self, poems, lines_per):
        # все строки батча одним параллельным вызовом (кэш внутри Accentuator)
        flat = [ln for lns in lines_per for ln in lns]
        acc_flat = self.accent.map_lines(flat)
        mets, rhys, schemes = [], [], []
        it = iter(acc_flat)
        for lns in lines_per:
            acc_lines = [next(it) for _ in lns]
            m, met = poem_meter(acc_lines)
            r, sch = rhyme_score(acc_lines)
            mets.append(m)
            rhys.append(r)
            schemes.append(sch)
        return mets, rhys, schemes

    def __call__(self, completions, topic=None, **kwargs):
        t0 = time.time()
        self.call_n += 1
        poems = []
        for c in completions:
            if isinstance(c, list):
                c = c[-1]["content"] if c else ""
            from prompts import extract_poem
            poems.append(extract_poem(c))
        lines_per = [extract_lines(p) for p in poems]

        # --- формат: структура + реальность слов + глагольность строк
        realness = self.word_realness(poems)
        verbfrac = self.verb_fraction(lines_per)
        fmt = []
        for p, lns, real, vf in zip(poems, lines_per, realness, verbfrac):
            n = len(lns)
            s = 0.0
            if 4 <= n <= 8:
                s += 0.3
            elif 3 == n or 8 < n <= 10:
                s += 0.15
            else:
                s += 0.0
            lens = [len(ln) for ln in lns]
            wpl = [len(words_of(ln)) for ln in lns]
            if lens and all(8 <= L <= 80 for L in lens) and (sum(wpl) / max(1, len(wpl)) >= 3.0):
                s += 0.15
            if cyr_ratio(p) > 0.9:
                s += 0.1
            ws = [w.lower() for ln in lns for w in words_of(ln)]
            if ws:
                from collections import Counter
                if max(Counter(ws).values()) <= 0.35 * len(ws):
                    s += 0.07
            # 0.18 за реальность слов: «ыыы ыы» -> ~0
            s += 0.18 * real
            # 0.2 за глагольность: салат «Луна и весна» без глаголов -> ~0
            s += 0.2 * vf
            if len(set(lns)) < 0.8 * max(1, n):
                s *= 0.5
            fmt.append(min(1.0, s))

        # --- тема/связность
        topic = topic if isinstance(topic, str) else (topic[0] if topic else "")
        topics_batch = topic if isinstance(topic, list) else [topic] * len(poems)
        t_scores, c_scores = [], []
        # TRL передаёт колонку topic как список по батчу
        if isinstance(topic, list) and len(topic) == len(poems):
            for tp in topic:
                pass
        tp_list = topic if isinstance(topic, list) else [topic] * len(poems)
        # считаем по-темно (обычно в батче 1-4 темы)
        e5_extra, lex_extra = [0.0] * len(poems), [0.0] * len(poems)
        for tp in dict.fromkeys([t for t in tp_list if t]):
            idxs = [i for i, t in enumerate(tp_list) if t == tp]
            ts, cs, es, ls = self.topic_scores(tp, [poems[i] for i in idxs],
                                               [lines_per[i] for i in idxs])
            for i, v in zip(idxs, ts):
                t_scores.append((i, v))
            for i, v in zip(idxs, cs):
                c_scores.append((i, v))
            for i, v in zip(idxs, es):
                e5_extra[i] = v
            for i, v in zip(idxs, ls):
                lex_extra[i] = v
        t_scores = [v for _, v in sorted(t_scores)] or [0.0] * len(poems)
        c_scores = [v for _, v in sorted(c_scores)] or [0.0] * len(poems)

        # --- метр/рифма
        mets, rhys, schemes = self.meter_scores(poems, lines_per)

        # --- беглость: PPL * анти-зацикливание
        if self.judge is not None:
            lps = self.judge.log_ppl(poems)
            tdiv = self.token_diversity(poems)
            flu = [self.fluency(lp) * td for lp, td in zip(lps, tdiv)]
        else:
            lps = [0.0] * len(poems)
            flu = [0.5] * len(poems)

        # --- осмысленность (LLM-судья, калибровано по корпусу и салатам)
        if self.llm_judge is not None:
            sense_raw = self.llm_judge.score(tp_list, poems)
            span = max(0.05, self.judge_hi - self.judge_lo)
            sense = [max(0.0, min(1.0, (s - self.judge_lo) / span)) for s in sense_raw]
        else:
            sense_raw = [0.0] * len(poems)
            sense = [0.5] * len(poems)

        # --- разнообразие: внутри GRPO-группы + антишаблон + новизна лексики
        bigs = [bigrams(p) for p in poems]
        div = [0.7] * len(poems)
        G = self.num_generations
        if G and len(poems) >= G:
            for g0 in range(0, len(poems) - G + 1, G):
                grp = range(g0, g0 + G)
                for i in grp:
                    mx = max((jac(bigs[i], bigs[j]) for j in grp if j != i), default=0.0)
                    ex = jac(bigs[i], EXAMPLE_BIGRAMS) if EXAMPLE_BIGRAMS else 0.0
                    div[i] = max(0.0, 1.0 - mx) * (1.0 if ex < 0.35 else max(0.0, 1.0 - 1.5 * (ex - 0.35)))
        # скользящая частотность лемм: штрафуем глобально зацикленную лексику
        if self._word_counts is not None:
            for i, p in enumerate(poems):
                lems = [self._morph.parse(w.lower())[0].normal_form for w in words_of(p)]
                if not lems:
                    continue
                hot = sum(1 for l in lems if self._word_counts.get(l, 0) >= self._hot_cap)
                novelty = 1.0 - hot / len(lems)
                div[i] *= (0.35 + 0.65 * novelty)
            # обновление скользящих частот (забывание 0.85)
            for l, c in self._word_counts.items():
                self._word_counts[l] = c * 0.85
            for p in poems:
                for w in words_of(p):
                    lw = self._morph.parse(w.lower())[0].normal_form
                    self._word_counts[lw] = self._word_counts.get(lw, 0) + 1

        # --- итог
        # v3.2: LLM-судья (sense) 0.12, метр усилен до 0.24, PPL снижен до 0.04
        W = dict(topic=0.20, coh=0.05, meter=0.24, rhyme=0.18, sense=0.12,
                 flu=0.04, div=0.09, fmt=0.08)
        if self.weights:
            W.update(self.weights)
        totals, details = [], []
        for i in range(len(poems)):
            rhyme_gated = rhys[i] * (0.3 + 0.7 * mets[i])
            total = (W["topic"] * t_scores[i] + W["coh"] * c_scores[i] +
                     W["meter"] * mets[i] + W["rhyme"] * rhyme_gated +
                     W["sense"] * sense[i] + W["flu"] * flu[i] +
                     W["div"] * div[i] + W["fmt"] * fmt[i])
            n = len(lines_per[i])
            if n < 3 or n > 12:
                total *= 0.1
            if cyr_ratio(poems[i]) < 0.8:
                total *= 0.2
            # гейт настоящих слов: «ыыы ыы» и битые токены гасятся почти в ноль
            if realness[i] < 0.85:
                total *= max(0.0, realness[i] / 0.85)
            totals.append(float(total))
            details.append({
                "topic": round(t_scores[i], 3), "topic_e5": round(e5_extra[i], 3),
                "topic_lex": round(lex_extra[i], 3), "coh": round(c_scores[i], 3),
                "meter": round(mets[i], 3), "rhyme": round(rhys[i], 3),
                "rhyme_gated": round(rhyme_gated, 3), "flu": round(flu[i], 3),
                "logppl": round(lps[i], 3), "div": round(div[i], 3),
                "sense": round(sense[i], 3), "sense_raw": round(sense_raw[i], 3),
                "fmt": round(fmt[i], 3), "real": round(realness[i], 3),
                "verbs": round(verbfrac[i], 3),
                "n_lines": n, "scheme": schemes[i], "reward": round(totals[i], 4),
            })

        if self.log_path:
            agg = {k: round(sum(d.get(k, 0) for d in details) / len(details), 4)
                   for k in details[0] if k not in ("scheme",)}
            agg["call"] = self.call_n
            agg["n"] = len(poems)
            agg["topic_name"] = tp_list[0] if tp_list else ""
            agg["dt_s"] = round(time.time() - t0, 2)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(agg, ensure_ascii=False) + "\n")

        self.last_details = details
        self.last_poems = poems
        return totals


def bigrams(text: str):
    ws = [w.lower() for w in words_of(text)]
    return set(zip(ws, ws[1:]))


def jac(a: set, b: set):
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


CURATED_FALLBACK = [
    "море и одиночество", "маяк и надежда", "зима и детство", "дорога и память",
    "письмо и прощание", "сад и юность", "поезд и тоска", "свеча и молитва",
    "мост и встреча", "лес и тайна", "река и время", "звёзды и мечта",
]


def analyze(reward: PoemReward, text: str, topic: str):
    """Одно стихотворение -> детали (для калибровки/eval/ноутбука)."""
    r = reward([text], topic=topic)
    return reward.last_details[0], r[0]
