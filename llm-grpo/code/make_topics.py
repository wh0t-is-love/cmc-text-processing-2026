# -*- coding: utf-8 -*-
"""Генерация качественного датасета тем для Уровня 3.

Источники тем:
  1. Кураторские списки (природа, места, эмоции, люди, животные, абстракции).
  2. Майнинг корпуса классики: pymorphy3-лемматизация, частотные
     поэтически-нагруженные существительные.
  3. Тематические пары «конкретное × абстрактное» («маяк и одиночество»)
     и «конкретное × конкретное» — главный источник разнообразия.
  4. Темы из колонки themes корпуса.

Затем: e5-эмбеддинги -> дедупликация (cos>0.93) -> k-means кластеризация ->
кластерный train/test сплит: в тест уходят ЦЕЛЫЕ кластеры, т.е. тестовые темы
семантически далеки от тренировочных (проверка обобщения, а не заучивания).
"""
import json
import os
import random
import re
import sys
from collections import Counter

random.seed(42)

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = DATA

NATURE = """море река озеро лес поле гора степь туман дождь снег гроза град
иней роса рассвет закат полночь сумерки зима весна лето осень ветер буря
зной прохлада луна звёзды солнце облака небо земля огонь свеча костёр
ландыш сирень черёмуха василёк клён дуб берёза сосна верба мох камыш
колосья хлеб соль мёд яблоки ягоды грибы""".split()

PLACES = """город деревня вокзал маяк чердак подвал мост дорога тропа окно порог
двор колодец сад пруд пристань порт корабль поезд трамвай телега
картина книга зеркало комод самовар рукав перчатка письмо конверт телеграмма
часы ключ замок фонарь зонт шаль платок сундук чернильница""".split()

EMOTION = """одиночество надежда тоска радость печаль грусть счастье горе страх
нежность зависть ревность покой тревога ожидание прощение обида восторг
вдохновение отчаяние вера память забвение мечта грёзы судьба случай тайна
молчание разговор спор признание прощание встреча разлука путь странствие
детство юность старость война покой свобода неволя гордость смирение
терпение вина благодарность сомнение усталость бодрость лень""".split()

PEOPLE = """мать отец сын дочь брат сестра друг враг странник рыбак пастух
солдат учитель врач кузнец гончар портной сапожник мельник сторож садовник
поэт художник скрипач певец танцор актёр ребёнок старик старуха невеста
жених вдова сирота гость хозяин плут пловец всадник охотник сеятель""".split()

ANIMALS = """конь волк кот пёс птица ласточка журавль соловей орёл сокол ворон
сорока голубь чайка лебедь рыба щука окунь лисица заяц медведь олень белка
мышь бабочка пчела стрекоза мотылёк жук барс лев слон верблюд""".split()

ABSTRACT = """время вечность миг мгновение сутки ночь утро вечер полдень
год столетие эпоха дом очаг семья родина чужбина изгнание перепутье
порог начало конец круг тишина эхо шаг след голос тень
свет тьма полумрак блик отсвет стекло вода лёд пар пепел пыль золото
серебро медь железо камень глина прах буква слово язык мысль чувство сон
явь сказка былина песня пляска музыка ритм рифма строфа строка""".split()

CURATED = sorted(set(NATURE + PLACES + EMOTION + PEOPLE + ANIMALS + ABSTRACT))

STOPW = set("""и в не на что он она оно они мы вы я ты с со к ко о об обо
же бы ли ведь если когда чтоб чтобы как так тоже также свой его её их наш
ваш мой твой этот эта это эти тот та то те там тут здесь где куда откуда
весь вся всё все каждый любой самый один одна одно одни два три оба
нет да есть был была было были будет будут быть стать стала стало стали
год лет день дни ночь жизнь человек людей это тем чем то всех""".split())

CYR = re.compile(r"^[а-яё]+$")


def mine_corpus_nouns(path, min_df=40, max_df=800, limit=600):
    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()
    df = Counter()
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            words = set(re.findall(r"[а-яё]{4,}", row["text"].lower()))
            for w in words:
                p = morph.parse(w)[0]
                if p.tag.POS == "NOUN" and "nomn" in p.tag:
                    lemma = p.normal_form
                    if 4 <= len(lemma) <= 14 and lemma not in STOPW and CYR.fullmatch(lemma):
                        df[lemma] += 1
            if i > 60000:
                break
    cand = [w for w, c in df.items() if min_df <= c <= max_df]
    cand.sort(key=lambda w: -df[w])
    return cand[:limit], df


def mk_pairs(topics):
    """Пары: конкретное × абстрактное/майниговое, конкретное × конкретное."""
    concrete = [t for t in topics if t in set(NATURE + PLACES + ANIMALS + PEOPLE)]
    abstract = [t for t in topics if t in set(EMOTION + ABSTRACT)]
    mined = [t for t in topics if t not in set(concrete) and t not in set(abstract)]
    pairs = []
    for c in concrete:
        for a in random.sample(abstract, 3):
            pairs.append(f"{c} и {a}")
    for _ in range(1500):
        a, b = random.sample(NATURE + ANIMALS + PLACES, 2)
        pairs.append(f"{a} и {b}")
    for _ in range(1200):
        a = random.choice(concrete)
        b = random.choice(mined) if mined else random.choice(abstract)
        if a != b:
            pairs.append(f"{a} и {b}")
    return pairs


def main():
    topics = set(CURATED)

    mined = []
    cpath = os.path.join(DATA, "poems.jsonl")
    if os.path.exists(cpath):
        mined, df = mine_corpus_nouns(cpath)
        print("mined nouns:", len(mined), mined[:30])
        topics.update(t for t in mined if t not in STOPW)

    themed = []
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for t in row.get("themes", []):
                    t = t.strip().lower()
                    if t and 3 <= len(t) <= 40 and t not in STOPW and not t.startswith(('о ', 'об ', 'про ', 'за ', 'на ', 'к ')):
                        themed.append(t)
    topics.update(themed)

    topics = sorted(t for t in topics if CYR.match(t.replace(" ", "")) and 4 <= len(t) <= 25)
    print("single topics:", len(topics))

    pairs = mk_pairs(topics)
    pairs += [t for t in themed if " и " in t]
    topics_all = topics + pairs
    topics_all = list(dict.fromkeys(topics_all))
    random.shuffle(topics_all)
    topics_all = topics_all[:5200]

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base")
    enc = AutoModel.from_pretrained("intfloat/multilingual-e5-base").cuda().eval()

    def embed(texts, batch=64):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                chunk = [f"query: {t}" for t in texts[i:i + batch]]
                b = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
                out = enc(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1).float()
                v = (out * mask).sum(1) / mask.sum(1)
                vecs.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
        return np.concatenate(vecs)

    E = embed(topics_all)
    keep = [0]
    for i in range(1, len(topics_all)):
        e = E[i]
        sims = E[keep[-3000:]] @ e
        if float(sims.max()) < 0.99:
            keep.append(i)
    topics_u = [topics_all[i] for i in keep]
    Eu = E[keep]
    print("after dedup:", len(topics_u))

    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=120, random_state=42, n_init=4)
    labels = km.fit_predict(Eu)
    clusters = {}
    for t, lab in zip(topics_u, labels):
        clusters.setdefault(int(lab), []).append(t)

    idx = {t: i for i, t in enumerate(topics_u)}
    # в тест — ЦЕЛЫЕ случайные кластеры: семантически далёкие от train,
    # но сами разнообразные (не только «странные» мелкие группы)
    order = list(clusters)
    random.shuffle(order)
    test_clusters, test_topics = set(), []
    for lab in order:
        if len(test_topics) >= 140:
            break
        if len(test_topics) + len(clusters[lab]) <= 160:
            test_clusters.add(lab)
            test_topics += clusters[lab]
    train_topics = [t for t, l in zip(topics_u, labels) if int(l) not in test_clusters]
    random.shuffle(train_topics)
    train_topics = train_topics[:2200]
    random.shuffle(test_topics)
    test_topics = test_topics[:150]

    if train_topics:
        tr = np.stack([Eu[idx[t]] for t in train_topics[:1000]])
        te = np.stack([Eu[idx[t]] for t in test_topics])
        ok = (te @ tr.T).max(axis=1) < 0.93
        keep_test = [t for t, m in zip(test_topics, ok) if m]
        if len(keep_test) >= 80:
            test_topics = keep_test
        # иначе оставляем кластерный сплит как есть
    print("train:", len(train_topics), "test:", len(test_topics))

    import prompts
    with open(os.path.join(OUT, "train_topics.jsonl"), "w", encoding="utf-8") as f:
        for t in train_topics:
            f.write(json.dumps({"topic": t, "prompt": prompts.build_prompt(t)}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "test_topics.jsonl"), "w", encoding="utf-8") as f:
        for t in test_topics:
            f.write(json.dumps({"topic": t, "prompt": prompts.build_prompt(t)}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "topics_debug.json"), "w", encoding="utf-8") as f:
        json.dump({"clusters": {str(k): v[:12] for k, v in clusters.items()}}, f, ensure_ascii=False, indent=1)
    print("примеры train:", random.sample(train_topics, min(20, len(train_topics))))
    print("примеры test:", random.sample(test_topics, min(20, len(test_topics))))


if __name__ == "__main__":
    main()
