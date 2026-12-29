"""Synthetic data for the CPU smoke test."""
import random
from .utils import norm_answer


def fake_datasets():
    """Small synthetic 2-hop world for local dry runs."""
    rng = random.Random(0)
    people = [f"person{i}" for i in range(60)]
    cities = [f"city{i}" for i in range(20)]
    countries = [f"country{i}" for i in range(6)]
    city_of = {p: rng.choice(cities) for p in people}
    country_of = {c: rng.choice(countries) for c in cities}
    paras = [(p, f"{p} was born in {city_of[p]} and worked as a writer .") for p in people] + \
            [(c, f"{c} is a city located in {country_of[c]} .") for c in cities]
    qs = []
    for i, p in enumerate(people):
        c = city_of[p]
        qs.append(dict(qid=f"fk_{i}", question=f"in which country was {p} born ?", golds=[country_of[c]], hops=2 + (i % 3),
                       gold_titles=[p, c], paras=paras))
    return qs


def fake_embed(texts, d):
    """hashed bag of words, unit norm (fake mode only)"""
    import numpy as np, zlib
    out = np.zeros((len(texts), d), np.float32)
    for i, t in enumerate(texts):
        for w in norm_answer(t).split():
            out[i, zlib.crc32(w.encode()) % d] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
