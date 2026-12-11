#!/usr/bin/env python3
"""
Tes courses dans le bon ordre : problème du voyageur de commerce (recherche opérationnelle).
Ville fictive en grille (7 x 7 carrefours). Distances en blocs (Manhattan), routes le long des rues.

Hypothèses de conversion (modifiables) : 1 bloc = 120 m, vitesse moyenne 30 km/h (feux compris), 7 L/100 km.
Usage : python courses_core.py        (auto-tests, écrit results/instance.json)
"""
import itertools
import json
import os
import random

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GRID = 7
BLOCK_M, SPEED_KMH, L_PER_100 = 120, 30, 7
P = 12.0                    # période spatiale de la scène 3D (un bloc + sa rue)
HOME = (0, 3)
NAMES = ["Pharmacie", "Boulangerie", "École", "Banque", "Marché", "Poste", "Station-service"]


def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def route_length(stops, order):
    pts = [HOME] + [stops[i] for i in order] + [HOME]
    return sum(dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def optimal(stops):
    """Held-Karp : programmation dynamique sur les sous-ensembles (n = 7 : 2^7 · 7 · 7 opérations)."""
    n = len(stops)
    d0 = [dist(HOME, s) for s in stops]
    dd = [[dist(a, b) for b in stops] for a in stops]
    INF = 10 ** 9
    C = [[INF] * n for _ in range(1 << n)]
    par = [[-1] * n for _ in range(1 << n)]
    for i in range(n):
        C[1 << i][i] = d0[i]
    for mask in range(1, 1 << n):
        for j in range(n):
            c = C[mask][j]
            if c >= INF or not (mask >> j) & 1:
                continue
            for k in range(n):
                if (mask >> k) & 1:
                    continue
                m2 = mask | (1 << k)
                v = c + dd[j][k]
                if v < C[m2][k]:
                    C[m2][k] = v
                    par[m2][k] = j
    full = (1 << n) - 1
    best, last = min((C[full][j] + d0[j], j) for j in range(n))
    order, mask, j = [], full, last
    while j != -1:
        order.append(j)
        pj = par[mask][j]
        mask ^= 1 << j
        j = pj
    return best, order[::-1]


def brute_force(stops):
    best = min(itertools.permutations(range(len(stops))), key=lambda o: route_length(stops, o))
    return route_length(stops, best), list(best)


def nearest_neighbor(stops):
    left, cur, order = list(range(len(stops))), HOME, []
    while left:
        j = min(left, key=lambda k: (dist(cur, stops[k]), k))
        order.append(j)
        left.remove(j)
        cur = stops[j]
    return order


def to_world(node):
    return (6.0 + P * node[0], 6.0 + P * node[1])


def polyline(stops, order):
    """Segments (x1, z1, x2, z2) le long des rues : horizontal d'abord, puis vertical."""
    pts = [HOME] + [stops[i] for i in order] + [HOME]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        corner = (b[0], a[1])
        for p, q in ((a, corner), (corner, b)):
            if p != q:
                x1, z1 = to_world(p)
                x2, z2 = to_world(q)
                segs.append((x1, z1, x2, z2))
    return segs


def make_instance(seed=3):
    rng = random.Random(seed)
    nodes = [(i, j) for i in range(GRID) for j in range(GRID) if (i, j) != HOME]
    stops = rng.sample(nodes, len(NAMES))
    return stops


def selftest():
    lines, res = [], {}
    stops = make_instance()
    lst = list(range(len(stops)))
    L_list = route_length(stops, lst)
    nn = nearest_neighbor(stops)
    L_nn = route_length(stops, nn)
    L_opt, o_opt = optimal(stops)
    L_bf, o_bf = brute_force(stops)
    assert L_opt == L_bf == route_length(stops, o_opt)
    lines.append(f"1. Instance (graine 3) : maison {HOME}, 7 courses sur une grille {GRID} × {GRID} carrefours")
    for nm, s in zip(NAMES, stops):
        lines.append(f"   - {nm} : carrefour {s}")
    lines.append(f"   - ordre de la liste : {L_list} blocs ; plus proche voisin : {L_nn} blocs ; optimal : {L_opt} blocs")
    lines.append(f"   - programmation dynamique (Held-Karp) et énumération des {len(list(itertools.permutations(range(7))))} ordres donnent la même longueur optimale ({L_opt} blocs)")
    km = lambda b: b * BLOCK_M / 1000
    res.update({"stops": stops, "names": NAMES, "home": HOME,
                "L_list": L_list, "L_nn": L_nn, "L_opt": L_opt,
                "order_list": lst, "order_nn": nn, "order_opt": o_opt})
    sav_b = L_list - L_opt
    lines.append(f"   - économie ordre de la liste → optimal : {sav_b} blocs = {km(sav_b):.2f} km ({100 * sav_b / L_list:.0f} %), "
                 f"{km(sav_b) / SPEED_KMH * 60:.0f} min de conduite, {km(sav_b) * L_PER_100 / 100:.2f} L d'essence (hypothèses : 120 m par bloc, 30 km/h, 7 L/100 km)")
    res["saving"] = {"blocks": sav_b, "km": km(sav_b), "pct": 100 * sav_b / L_list,
                     "min": km(sav_b) / SPEED_KMH * 60, "litres": km(sav_b) * L_PER_100 / 100}

    # 2. Les segments le long des rues ont la longueur annoncée
    for name, order in (("liste", lst), ("optimal", o_opt)):
        segs = polyline(stops, order)
        tot = sum(abs(x2 - x1) + abs(z2 - z1) for x1, z1, x2, z2 in segs) / P
        assert abs(tot - route_length(stops, order)) < 1e-9
        assert len(segs) <= 24
    lines.append("2. Routes dessinées le long des rues : longueur des segments = longueur en blocs (vérifié), au plus 24 segments par route")

    # 3. Statistiques sur des listes aléatoires
    rng = random.Random(1)
    nodes = [(i, j) for i in range(GRID) for j in range(GRID) if (i, j) != HOME]
    N = 3000
    sav_opt, sav_nn, gap_nn = [], [], []
    for _ in range(N):
        s = rng.sample(nodes, 7)
        a = route_length(s, list(range(7)))
        b = route_length(s, nearest_neighbor(s))
        c, _ = optimal(s)
        sav_opt.append(100 * (a - c) / a)
        sav_nn.append(100 * (a - b) / a)
        gap_nn.append(100 * (b - c) / c)
    res["mc"] = {"n": N, "saving_opt_mean": float(np.mean(sav_opt)), "saving_opt_p10": float(np.percentile(sav_opt, 10)),
                 "saving_opt_p90": float(np.percentile(sav_opt, 90)), "saving_nn_mean": float(np.mean(sav_nn)),
                 "nn_gap_mean": float(np.mean(gap_nn)), "nn_gap_max": float(np.max(gap_nn))}
    m = res["mc"]
    lines.append(f"3. {N} listes aléatoires de 7 courses (mêmes règles de ville) :")
    lines.append(f"   - économie moyenne de l'ordre optimal sur l'ordre de la liste : {m['saving_opt_mean']:.0f} % "
                 f"(10e centile {m['saving_opt_p10']:.0f} %, 90e centile {m['saving_opt_p90']:.0f} %)")
    lines.append(f"   - plus proche voisin : économie moyenne {m['saving_nn_mean']:.0f} %, il reste en moyenne {m['nn_gap_mean']:.0f} % au-dessus de l'optimum (au pire {m['nn_gap_max']:.0f} %)")
    return lines, res


if __name__ == "__main__":
    lines, res = selftest()
    print("\n".join(lines))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "instance.json"), "w"), indent=1)
