#!/usr/bin/env python3
"""
Rend la vidéo 3D « Tes courses dans le bon ordre » : lancer de rayons WebGL (SwiftShader) piloté par Playwright.
Les données (ordres, longueurs) viennent de results/instance.json (python courses_core.py).

Usage : python render_frames.py count                 nombre d'images par acte
        python render_frames.py preview               quelques images clés dans /tmp/prev_*.png
        python render_frames.py render [début fin]    rend les images manquantes dans results/frames/
        python render_frames.py assemble              assemble results/courses_ville.mp4
"""
import asyncio
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from playwright.async_api import async_playwright

import courses_core as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FRAMES = os.path.join(RES, "frames")
ARGS = ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist", "--enable-webgl"]
FPS = 20
P = C.P

INST = json.load(open(os.path.join(RES, "instance.json")))
STOPS = [tuple(s) for s in INST["stops"]]
NAMES = INST["names"]
HOME = tuple(INST["home"])
ORDER_LIST, ORDER_OPT = INST["order_list"], INST["order_opt"]
L_LIST, L_OPT, L_NN = INST["L_list"], INST["L_opt"], INST["L_nn"]
MC, SAV = INST["mc"], INST["saving"]

PIN_RGB = [(0.10, 0.78, 0.45), (0.98, 0.72, 0.10), (0.25, 0.55, 1.0), (0.68, 0.38, 0.92), (1.0, 0.50, 0.15),
           (1.0, 0.45, 0.70), (0.15, 0.80, 0.85)]
HOME_RGB = (0.55, 0.65, 1.0)
COL_A, COL_B = (0.95, 0.25, 0.20), (0.20, 0.85, 0.35)


def hexc(c):
    return "#%02x%02x%02x" % tuple(int(255 * v * 0.85) for v in c)


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def node_world(n):
    return 6.0 + P * n[0], 6.0 + P * n[1]


def pin_pos(n):
    x, z = node_world(n)
    return [x - 1.6, 0.0, z - 1.6]


PINS = [pin_pos(s) for s in STOPS] + [pin_pos(HOME)]
KM = C.BLOCK_M / 1000.0


def km_of(blocks):
    return blocks * KM


def min_of(blocks):
    return km_of(blocks) / C.SPEED_KMH * 60


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------- trajets
def rounded_path(wps, r=1.7):
    pts = [np.array(wps[0], float)]
    for k in range(1, len(wps) - 1):
        a, c, b = (np.array(wps[k + d], float) for d in (-1, 0, 1))
        din, dout = (c - a) / np.linalg.norm(c - a), (b - c) / np.linalg.norm(b - c)
        if abs(float(np.dot(din, dout))) > 0.99:
            pts.append(c)
            continue
        A, B = c - din * r, c + dout * r
        for t in np.linspace(0, 1, 12):
            pts.append((1 - t) ** 2 * A + 2 * (1 - t) * t * c + t ** 2 * B)
    pts.append(np.array(wps[-1], float))
    pts = np.array(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    keep = np.r_[True, seg > 1e-9]
    pts, cum = pts[keep], cum[keep]
    s = np.arange(0, cum[-1], 0.1)
    x = np.interp(s, cum, pts[:, 0])
    z = np.interp(s, cum, pts[:, 1])
    return s, np.c_[x, z]


class Route:
    def __init__(self, order):
        self.order = order
        self.segs = C.polyline(STOPS, order)
        self.cum, tot = [], 0.0
        for x1, z1, x2, z2 in self.segs:
            self.cum.append(tot)
            tot += abs(x2 - x1) + abs(z2 - z1)
        self.sharp_total = tot
        wps = [self.segs[0][:2]] + [sg[2:] for sg in self.segs]
        self.s, self.xz = rounded_path(wps)
        # distances d'arrêt le long du trajet arrondi et le long du trajet « net »
        self.stop_s, self.stop_sharp = [], []
        prev, sharp = 0.0, 0.0
        pts = [HOME] + [STOPS[i] for i in order] + [HOME]
        for k, node in enumerate(pts[1:], 1):
            sharp += C.dist(pts[k - 1], node) * P
            w = np.array(node_world(node))
            if k == len(pts) - 1:
                self.stop_s.append(self.s[-1])
            else:
                d = np.linalg.norm(self.xz - w, axis=1)
                idx = np.where((self.s >= prev + 1.0) & (d < 1.4))[0]
                self.stop_s.append(self.s[idx[0]] if len(idx) else self.s[-1])
            self.stop_sharp.append(sharp)
            prev = self.stop_s[-1]
        self.total = self.s[-1]

    def timeline(self, vmax=3.4, pause=6, hold=16):
        """Liste de (s_conduite, pause_en_cours, nb_arrêts_faits)."""
        frames, s, v, k = [], 0.0, 0.0, 0
        n_stops = len(self.stop_s)
        while True:
            tgt = self.stop_s[k]
            if s >= tgt - 0.03:
                s = tgt
                frames.append((s, True, k + 1))
                if k == n_stops - 1:
                    break
                for _ in range(pause - 1):
                    frames.append((s, True, k + 1))
                k += 1
                v = 0.0
                continue
            vt = min(vmax, max(0.9, (tgt - s) * 0.35))
            v = min(vt, v + 0.4)
            s = min(tgt, s + v)
            frames.append((s, False, k))
        done = n_stops
        for _ in range(hold):
            frames.append((self.total, True, done))
        return frames

    def pos_yaw(self, s):
        i = min(len(self.s) - 2, int(s / 0.1))
        a, b = self.xz[max(0, i - 2)], self.xz[min(len(self.xz) - 1, i + 3)]
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        return self.xz[i], yaw

    def s_trail(self, s):
        xs = [0.0] + self.stop_s
        ys = [0.0] + self.stop_sharp
        return float(np.interp(s, xs, ys))


R_A, R_B = Route(ORDER_LIST), Route(ORDER_OPT)


def route_dict(r, prog, col):
    return dict(segs=[list(sg) for sg in r.segs], cum=r.cum, prog=prog, col=list(col))


EMPTY = dict(segs=[], cum=[], prog=0.0, col=[0, 0, 0])


# --------------------------------------------------------------------------- actes
N_A, N_D = 70, 70
TL_B, TL_C = R_A.timeline(), R_B.timeline()
N_B, N_C = len(TL_B), len(TL_C)
TOTAL = N_A + N_B + N_C + N_D


def counts():
    return dict(A=N_A, B=N_B, C=N_C, D=N_D, total=TOTAL, seconds=TOTAL / FPS)


def base_state():
    return dict(
        cam=dict(pos=[0, 80, 0], target=[42, 0, 42], fovK=1.45),
        car=dict(pos=[0, 0, 0], yaw=0.0, col=[1, 1, 1], on=False),
        pins=PINS, pinS=[1.0] * 8, pinCol=[list(c) for c in PIN_RGB] + [list(HOME_RGB)],
        routeA=EMPTY, routeB=EMPTY, labels=[], top="", list="", right="", cap="")


def list_html(rows):
    """rows : liste de (couleur_hex, texte, état) avec état 'faite', 'attente' ou ''."""
    out = []
    for col, txt, st in rows:
        mark = "✓" if st == "faite" else "•"
        opa = 0.45 if st == "faite" else 1.0
        out.append(f"<div style='opacity:{opa}'><span style='color:{col};font-weight:900'>{mark}</span> {txt}</div>")
    return "".join(out)


# caméra de poursuite : elle suit le trajet de la voiture sur la route (toujours dans la rue, jamais dans un bâtiment)
def path_point(route, s):
    """Point du trajet à l'abscisse s ; avant le départ et après l'arrivée on prolonge dans l'axe de la rue."""
    if s <= 0:
        d = route.xz[min(len(route.xz) - 1, 30)] - route.xz[0]
        d = d / np.linalg.norm(d)
        return route.xz[0] + d * s
    if s >= route.total:
        d = route.xz[-1] - route.xz[max(0, len(route.xz) - 31)]
        d = d / np.linalg.norm(d)
        return route.xz[-1] + d * (s - route.total)
    return np.array([np.interp(s, route.s, route.xz[:, 0]), np.interp(s, route.s, route.xz[:, 1])])


def chase_cams(route, tl):
    cams, cars = [], []
    yaw = None
    cpos = None
    turn = None
    for s, _, _ in tl:
        pos, ty = route.pos_yaw(s)
        if yaw is None:
            yaw = ty
        yaw += wrap(ty - yaw) * 0.35
        back = path_point(route, s - 10.0)
        ahead = path_point(route, s + 4.5)
        v1, v2 = pos - back, ahead - pos
        if np.linalg.norm(v1) > 1e-6 and np.linalg.norm(v2) > 1e-6:
            ang = math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))))
        else:
            ang = 0.0
        turn_raw = min(1.0, ang / (math.pi / 6))
        turn = turn_raw if turn is None else turn + (turn_raw - turn) * 0.3
        want = np.array([back[0], 6.2 + 12.0 * turn, back[1]])
        cpos = want if cpos is None else cpos + (want - cpos) * 0.55
        cams.append(dict(pos=[float(v) for v in cpos], target=[float(ahead[0]), 0.8, float(ahead[1])], fovK=1.45))
        cars.append(dict(pos=[float(pos[0]), 0.0, float(pos[1])], yaw=float(yaw)))
    return cams, cars


CH_B = chase_cams(R_A, TL_B)
CH_C = chase_cams(R_B, TL_C)


def frame_state(g):
    st = base_state()
    if g < N_A:                                   # ---- acte A : survol, les courses apparaissent
        f = g
        th = -2.55 + 1.35 * f / (N_A - 1)
        rad, hgt = 98 - 18 * f / (N_A - 1), 66 - 14 * f / (N_A - 1)
        st["cam"] = dict(pos=[42 + rad * math.cos(th), hgt, 42 + rad * math.sin(th)], target=[42, 2, 42], fovK=1.45)
        st["pinS"] = [smooth((f - 6 - 6 * i) / 9) for i in range(7)] + [smooth((f - 2) / 9)]
        st["labels"] = [dict(i=i, on=st["pinS"][i] > 0.9, text=NAMES[i], badge=str(i + 1), color=hexc(PIN_RGB[i])) for i in range(7)]
        st["labels"].append(dict(i=7, on=st["pinS"][7] > 0.9, text="Maison", badge="", color="#335"))
        shown = sum(1 for v in st["pinS"][:7] if v > 0.9)
        st["top"] = "<div class='big'>Samedi matin : 7 courses à faire</div><div style='font-size:13px'>Départ et retour à la maison. Dans quel ordre y aller ?</div>"
        st["list"] = list_html([(hexc(PIN_RGB[i]), f"{i + 1}. {NAMES[i]}", "") for i in range(shown)])
        st["cap"] = "Ville fictive en grille (1 bloc = 120 m). La liste est dans l'ordre où on y a pensé."
        return st
    g -= N_A
    if g < N_B + N_C:                             # ---- actes B et C : le trajet
        optimal = g >= N_B
        f = g - N_B if optimal else g
        route, tl, (cams, cars), col = (R_B, TL_C, CH_C, COL_B) if optimal else (R_A, TL_B, CH_B, COL_A)
        s, pausing, done = tl[f]
        sd = route.s_trail(s)
        blocks = sd / P
        st["cam"] = cams[f]
        st["car"] = dict(pos=cars[f]["pos"], yaw=cars[f]["yaw"], col=list(col), on=True)
        key = "routeB" if optimal else "routeA"
        st[key] = route_dict(route, sd + 0.2, col)
        st['pinS'] = [0.5 if i in set(route.order[:min(done, len(route.order))]) else 1.0 for i in range(7)] + [1.0]
        order = route.order
        rank = {idx: k + 1 for k, idx in enumerate(order)}
        visited = set(order[:min(done, len(order))])
        st["pinCol"] = [([0.55 * c + 0.30 for c in PIN_RGB[i]] if i in visited else list(PIN_RGB[i])) for i in range(7)] + [list(HOME_RGB)]
        st["labels"] = [dict(i=i, on=True, text=NAMES[i], badge=str(rank[i]), color=hexc(PIN_RGB[i])) for i in range(7)]
        st["labels"].append(dict(i=7, on=True, text="Maison", badge="", color="#335"))
        title, tcol = ("Ordre optimal (calculé)", "#1e8449") if optimal else ("Ordre de ma liste", "#c0392b")
        n_done = min(done, 7)
        st["top"] = (f"<div class='big' style='color:{tcol}'>{title}</div>"
                     f"<div>Distance : <b>{fr(km_of(blocks), 2)} km</b> · conduite : <b>{fr(min_of(blocks), 1)} min</b></div>"
                     f"<div>Courses faites : <b>{n_done} / 7</b></div>")
        st["list"] = list_html([(hexc(PIN_RGB[i]), f"{rank[i]}. {NAMES[i]}", "faite" if i in visited else "") for i in sorted(range(7), key=lambda i: rank[i])])
        finished = done >= 8 or (s >= route.total - 0.05)
        L = L_OPT if optimal else L_LIST
        if finished:
            st["right"] = (f"<div class='big' style='color:{tcol}'>Terminé</div>"
                           f"<div><b>{L} blocs</b> = <b>{fr(km_of(L), 2)} km</b></div><div>≈ <b>{fr(min_of(L), 1)} min</b> au volant (30 km/h)</div>")
            st["cap"] = ("Mêmes courses, ordre calculé : on a testé les 5 040 ordres possibles et gardé le plus court."
                         if optimal else "On suit la liste dans l'ordre : on traverse la ville dans tous les sens.")
        else:
            st["cap"] = ("Mêmes courses, ordre calculé : on a testé les 5 040 ordres possibles et gardé le plus court."
                         if optimal else "On suit la liste dans l'ordre : on traverse la ville dans tous les sens.")
        return st
    g -= N_B + N_C                                 # ---- acte D : comparaison vue de dessus
    f = g
    st["cam"] = dict(pos=[42, 132, 12 + 10 * f / (N_D - 1)], target=[42, 0, 37], fovK=1.7)
    st["routeA"] = route_dict(R_A, 1e9, COL_A)
    st["routeB"] = route_dict(R_B, 1e9, COL_B)
    st["labels"] = [dict(i=i, on=True, text=NAMES[i], badge="", color="#333") for i in range(7)]
    st["labels"].append(dict(i=7, on=True, text="Maison", badge="", color="#335"))
    a = smooth(f / 25)
    wA, wB = 250 * a, 250 * a * L_OPT / L_LIST
    st["right"] = (
        "<div class='big'>Même courses, deux ordres</div>"
        f"<div class='row'><span style='color:#c0392b'><b>Ordre de la liste</b></span><span><b>{fr(km_of(L_LIST), 2)} km</b></span></div>"
        f"<div class='bar' style='width:{wA:.0f}px;background:#e05a4a'></div>"
        f"<div class='row'><span style='color:#1e8449'><b>Ordre optimal</b></span><span><b>{fr(km_of(L_OPT), 2)} km</b></span></div>"
        f"<div class='bar' style='width:{wB:.0f}px;background:#2eb85c'></div>"
        f"<div class='big' style='color:#1e8449'>−{fr(SAV['pct'], 0)} % de trajet</div>"
        f"<div style='font-size:12px'>≈ {fr(SAV['min'], 0)} min et {fr(SAV['litres'], 2)} L d'essence sur ce samedi (hypothèses : 120 m par bloc, 30 km/h, 7 L/100 km)</div>")
    st["cap"] = (f"Sur {MC['n']:,} listes aléatoires : −{fr(MC['saving_opt_mean'], 0)} % en moyenne (de −{fr(MC['saving_opt_p10'], 0)} % à −{fr(MC['saving_opt_p90'], 0)} %). "
                 f"« Aller au plus proche » : −{fr(MC['saving_nn_mean'], 0)} %, à {fr(MC['nn_gap_mean'], 0)} % de l'optimum en moyenne.").replace("3,000", "3 000")
    return st


async def render(frames_idx):
    os.makedirs(FRAMES, exist_ok=True)
    todo = [g for g in frames_idx if not os.path.exists(os.path.join(FRAMES, f"f_{g:04d}.png"))]
    print(f"{len(todo)} images à rendre sur {len(frames_idx)}", flush=True)
    if not todo:
        return
    async with async_playwright() as p:
        b = await p.chromium.launch(args=ARGS)
        pg = await b.new_page(viewport={"width": 800, "height": 576})
        await pg.goto("file://" + os.path.join(HERE, "scene.html"))
        err = await pg.evaluate("window.err")
        if err:
            print("ERREUR SHADER", err)
            return
        t0 = time.time()
        for n, g in enumerate(todo):
            await pg.evaluate("st=>renderFrame(st)", frame_state(g))
            await pg.screenshot(path=os.path.join(FRAMES, f"f_{g:04d}.png"))
            if n % 10 == 0:
                el = time.time() - t0
                print(f"image {g}  ({n + 1}/{len(todo)})  {el / (n + 1):.2f} s/image  reste ≈ {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} min", flush=True)
        await b.close()


def assemble():
    out = os.path.join(RES, "courses_ville.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES, "f_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out], check=True)
    print("vidéo :", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "count"
    if cmd == "count":
        print(counts())
    elif cmd == "preview":
        keys = {"A_fin": N_A - 1, "B_mid": N_A + N_B // 2, "B_fin": N_A + N_B - 4, "C_mid": N_A + N_B + N_C // 2, "D": TOTAL - 10}

        async def prev():
            async with async_playwright() as p:
                b = await p.chromium.launch(args=ARGS)
                pg = await b.new_page(viewport={"width": 800, "height": 576})
                await pg.goto("file://" + os.path.join(HERE, "scene.html"))
                for name, g in keys.items():
                    await pg.evaluate("st=>renderFrame(st)", frame_state(g))
                    await pg.screenshot(path=f"/tmp/prev_{name}.png")
                    print(name, g, flush=True)
                await b.close()
        asyncio.run(prev())
    elif cmd == "render":
        a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        z = int(sys.argv[3]) if len(sys.argv) > 3 else TOTAL
        asyncio.run(render(list(range(a, min(z, TOTAL)))))
    elif cmd == "assemble":
        assemble()
