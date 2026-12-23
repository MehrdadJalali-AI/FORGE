"""Figure 1. Panel a is a schematic; panels b-d are drawn from the corpus and the case study."""
from __future__ import annotations
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from scipy.sparse.csgraph import connected_components
from . import claims as C, graph as G

BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#1F6FB5", "#D9622B", "#0E9F86", "#1c2530", "#66717d", "#e6eaee"
SLATE = "#5b6b7b"
SKY, PEACH, MINT, FOG = "#e8f1f9", "#fcefe8", "#e5f5f2", "#f4f6f8"
mix = lambda c, t, w="#ffffff": tuple((1 - t) * np.array(plt.matplotlib.colors.to_rgb(c)) + t * np.array(plt.matplotlib.colors.to_rgb(w)))


def ball(ax, x, y, r, c, z=5, n=9, a=1.):
    """Shaded sphere from concentric discs (stays vector)."""
    for i in range(n): t = i / (n - 1); ax.add_patch(Circle((x - .32 * r * t, y + .34 * r * t), r * (1 - .86 * t), fc=mix(c, .75 * t ** 1.5), ec="none", alpha=a, zorder=z + i * .01))


def mof(ax, x, y, s, metal=BLUE, z=4):
    """One cage of a cubic framework: metal nodes, ring linkers and the pore."""
    P = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float); a, b = .5, .36
    R = np.array([[np.cos(a), 0, np.sin(a)], [np.sin(a) * np.sin(b), np.cos(b), -np.cos(a) * np.sin(b)], [-np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]]); Q = P @ R.T; xy = lambda q: (x + s * q[0], y + s * q[1])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.abs(P[i] - P[j]).sum() == 2:
                m = (Q[i] + Q[j]) / 2; zz = z + .5 + .4 * np.sign(m[2]) * (abs(m[2]) > .2); u = (Q[j] - Q[i]) / 2; ax.plot(*zip(xy(Q[i]), xy(Q[j])), color=mix("#7a8794", .35 if m[2] < 0 else 0), lw=1.5, zorder=zz, solid_capstyle="round")
                d = np.cross(P[j] - P[i], [1, 1, 1]) @ R.T; d /= np.linalg.norm(d); h = [m + .26 * (np.cos(t) * u / np.linalg.norm(u) + np.sin(t) * d) for t in np.arange(6) * np.pi / 3]; ax.add_patch(Polygon([xy(q) for q in h], fc=mix("#7a8794", .75), ec=mix("#55606b", .35 if m[2] < 0 else 0), lw=.9, zorder=zz + .01))
    ball(ax, x, y, .82 * s, "#f6c344", z=z + .5, a=.95)
    for q in Q: ball(ax, *xy(q), .2 * s, metal if q[2] >= 0 else mix(metal, .3), z=z + 1 + .1 * q[2])


def mark(ax, x, y, k, s=4.2, z=9):
    c = {"yes": BLUE, "add": AQUA, "no": ORANGE, "off": "#a9b1ba"}[k]
    if k in ("yes", "add"): ax.plot([x - s * .75, x - s * .15, x + s * .85], [y, y - s * .65, y + s * .75], color=c, lw=1.7, zorder=z, solid_capstyle="round", solid_joinstyle="round")
    else:
        for d in (-1, 1): ax.plot([x - s * .6, x + s * .6], [y - d * s * .6, y + d * s * .6], color=c, lw=1.6, zorder=z, solid_capstyle="round")


def panel(ax, x, y, w, h, fc, ec="none", lw=.8, r=7, z=1): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def head(ax, x, y, l, t): ax.text(x, y, l, weight="bold", size=10, va="center"); ax.text(x + 14, y, t, size=8.4, va="center")


def layout(A, rng, it=260):
    n = A.shape[0]; X = rng.normal(size=(n, 2)); W = (A.toarray() > 0).astype(float); k = 1.
    for t in range(it):
        D = X[:, None] - X[None]; d = np.sqrt((D ** 2).sum(-1)) + 1e-3; F = (D * (k * k / d ** 2 - W * d / k)[..., None]).sum(1); X += F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9) * np.minimum(np.linalg.norm(F, axis=1, keepdims=True), .3 * (1 - t / it) + .01)
    X -= X.mean(0); return X / (np.abs(X).max() + 1e-9)


def hand(ax, x, y, s, size, color="#2b4a78", z=12):
    """Handwriting drawn as outlines, so it looks the same on every computer. Returns the x position after the text."""
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    have = {f.name for f in fontManager.ttflist}; fam = next((f for f in ("Bradley Hand", "Noteworthy", "Comic Sans MS") if f in have), "DejaVu Sans"); P = lambda t: TextPath((0, 0), t, size=size, prop=FontProperties(family=fam))
    ax.add_patch(PathPatch(P(s).transformed(Affine2D().translate(x, y)), fc=color, ec=color, lw=.15, zorder=z)); return x + P(s + "|").get_extents().x1 - P("|").get_extents().x1


def note(ax, x, y, w, h):
    """The request as a handwritten note; the three underlined conditions return as the blue fields of step 1."""
    f = 11; ax.add_patch(Polygon([(x + 2, y - 2), (x + w + 2, y - 2), (x + w + 2, y + h - f - 1), (x + 2, y + h - 2)], fc="#dfe4e9", ec="none", zorder=1))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)], fc="#fffaf0", ec="#dccfae", lw=.9, zorder=2, joinstyle="round")); ax.add_patch(Polygon([(x + w, y + h - f), (x + w - f, y + h - f), (x + w - f, y + h)], fc="#efe3c4", ec="#dccfae", lw=.9, zorder=3, joinstyle="round"))
    t = 12.2
    for y1, L in ((y + 27, (("Zinc MOFs", 1), (" with ", 0), ("large pores", 1), (" and ", 0), ("open metal sites", 1), (",", 0))), (y + 9, (("for CO", 0), ("2", 2), (" capture screening", 0)))):
        q = x + 14
        for s, k in L:
            q1 = hand(ax, q, y1 - (2.5 if k == 2 else 0), s, t * (.65 if k == 2 else 1))
            if k == 1: u = np.linspace(q + 1, q1 - 1, 40); ax.plot(u, y1 - 4 + .7 * np.sin((u - q) / 6.5), color=BLUE, lw=1.3, zorder=11, solid_capstyle="round")
            q = q1


def draw(o, save):
    """Figure 1: one real request followed through the four steps. 1 unit = 1 pt at the printed size."""
    k, df = o.case, o.x.df; n, i = k["n"], k["i"]; name = lambda j: C._short(df.id[j]); rec = C.record(df.iloc[i]); me = name(i)
    zn, base, hid, y = k["zn"], k["base"], k["hid"], k["y"]; plain = np.array([len(name(j)) == 6 for j in range(len(df))])
    sure = np.flatnonzero(base & ~hid & y & plain)[0]; no = np.flatnonzero(zn & ~base & ~hid & y & plain)[0]  # first such records of the table
    W, H = 462, 304; fig = plt.figure(figsize=(W / 72, H / 72)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    T = lambda x, y, s, **a: ax.text(x, y, s, **{"size": 7.2, "va": "center", "zorder": 10, **a}); DG = "#0b6f5e"
    # request and database
    note(ax, 4, 257, 345, 45)
    mof(ax, 378, 281, 12.5); T(402, 288, f"{len(df):,} MOFs", weight="bold", size=8.8); T(402, 275, "some data missing", color=MUTE)
    # cards
    w, h, y0, X = 107, 198, 46, [1, 119, 237, 354]; c = y0 + 111
    for q, (x, fc, col, t, s) in enumerate(zip(X, (FOG, SKY, MINT, PEACH), (SLATE, BLUE, AQUA, ORANGE), ("Read", "Execute", "Complete", "Check"), ("several programs vote\non what was asked", "a missing entry stays\nunknown, not guessed", "unknown records join\nonly at a set error rate", "every sentence is run\nagainst the record"))):
        panel(ax, x, y0, w, h, fc); ax.add_patch(Circle((x + 15, y0 + h - 15), 8.5, fc=col, ec="none", zorder=3)); T(x + 15, y0 + h - 15.4, str(q + 1), color="white", weight="bold", ha="center", size=8); T(x + 29, y0 + h - 15.4, t, weight="bold", size=9.5); T(x + w / 2, y0 + 16, s, ha="center", color=MUTE, linespacing=1.25)
    # the record that is followed: one green thread through cards 2 to 4
    ax.plot([X[1] + w - 6, X[2] + w / 2], [c, c], color=AQUA, lw=2.2, zorder=2); ax.plot([X[2] + w / 2, X[3] + 12], [c, c], color=AQUA, lw=2.2, zorder=2)
    ax.plot([X[0] + w + 3, X[0] + w + 8, X[0] + w + 3], [c + 5, c, c - 5], color=INK, lw=1.8, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    # 1 read
    x = X[0]
    for d in (7, 3.5): panel(ax, x + 9 + d, c - 26 + d, w - 25, 76, "white", mix(INK, .75), .7, 5, 2)
    panel(ax, x + 9, c - 26, w - 25, 76, "white", mix(INK, .45), .8, 5, 3)
    for j, s in enumerate(("zinc", "large pore", "open metal site")): yy = c + 36 - 24 * j; panel(ax, x + 14, yy - 9, w - 35, 18, BLUE, r=9, z=4); T(x + 14 + (w - 35) / 2, yy - .4, s, color="white", weight="bold", ha="center")
    T(x + w / 2, c - 39, "CO$_2$ capture:", ha="center"); T(x + w / 2, c - 50, "purpose, not a filter", ha="center", color=MUTE)
    # 2 execute
    x = X[1]
    for j, (r, st, col) in enumerate(((sure, "match", BLUE), (i, "unknown", DG), (no, "no match", MUTE))):
        yy = c + 40 - 40 * j; panel(ax, x + 6, yy - 17.5, w - 12, 35, "white", AQUA if r == i else "none", 1.5, 5, 3); T(x + 12, yy + 9, name(r), weight="bold"); T(x + w - 12, yy + 9, st, color=col, ha="right", weight="bold")
        for a, l, v in zip((x + 11, x + 36, x + 66), ("Zn", "pore", "OMS"), ("yes", "yes" if df.PLD[r] > 5.9 else "off", "?" if r == i else "yes")):
            T(a, yy - 7, l, color=MUTE); b = a + {"Zn": 14, "pore": 21, "OMS": 25}[l]
            if v == "?": ax.add_patch(Rectangle((b - 5, yy - 12.5), 10.5, 11, fc="none", ec=AQUA, lw=1, ls=(0, (2, 1.4)), zorder=5)); T(b + .3, yy - 7.3, "?", weight="bold", ha="center", color=DG, size=7.6)
            else: mark(ax, b, yy - 7, v, 3.4)
    # 3 complete
    x = X[2]; cx = x + w / 2; pos = [(-31, 23), (31, 23), (0, -31)]; nb = sorted(k["nb"], key=lambda t: t[2])
    for (dx, dy), (j, yes, wt) in zip(pos, nb):
        ax.plot([cx, cx + dx], [c, c + dy], color=mix(BLUE, .35), lw={1.: 2, 2.: 3.6}.get(wt, 5), zorder=3, solid_capstyle="round"); ball(ax, cx + dx, c + dy, 9.5, BLUE if yes else ORANGE, z=5); T(cx + dx, c + dy - .5, ", ".join(df.metals[j]), color="white", weight="bold", ha="center")
        T(cx + dx, c + dy + 16 if dy > 0 else c + dy - 14.5, name(j), ha="center", weight="bold")
    ball(ax, cx, c, 13, AQUA, z=6); T(cx, c - .5, "?", color="white", weight="bold", ha="center", size=11); T(cx, c + 27, "all have\nOMS", ha="center", color=MUTE, linespacing=1.05)
    lo = .5; bx = lambda v: x + 12 + (w - 24) * (v - lo) / (1 - lo); yb = c - 71; ax.plot([bx(.5), bx(1)], [yb, yb], color="white", lw=5, solid_capstyle="round", zorder=3); ax.plot([bx(n["tab_score"]), bx(n["prov_score"])], [yb, yb], color=AQUA, lw=5, zorder=4)
    ax.add_patch(Circle((bx(n["tab_score"]), yb), 4, fc="#7f8a95", ec="white", lw=.8, zorder=5)); ax.add_patch(Circle((bx(n["prov_score"]), yb), 5, fc=AQUA, ec="white", lw=.8, zorder=6)); T(x + 10, yb + 11.5, "chance", color=MUTE); T(bx(n["prov_score"]) + 7, yb + 11.5, f"{n['tab_score']:.2f} → {n['prov_score']:.2f}", ha="right", weight="bold", color=DG)
    # 4 check
    x = X[3]; panel(ax, x + 9, c - 8.5, w - 18, 17, AQUA, r=8.5, z=4); T(x + w / 2, c - .5, f"{me} added", color="white", weight="bold", ha="center")
    for s, show, yy in ((f"The void fraction of {me} is {rec['VF']}.", f"The void fraction of\n{me} is {rec['VF']}.", c + 33), (f"{me} would capture carbon dioxide efficiently from flue gas.", f"{me} would capture\ncarbon dioxide efficiently\nfrom flue gas.", c - 38)):
        v = C.check_sentence(s, [rec], rec)[0]; ok = v == "supported"; L = show.count("\n") + 1; hh = 9 * L + 18; panel(ax, x + 5, yy - hh / 2, w - 10, hh, "white", BLUE if ok else ORANGE, 1, 5, 3); ax.plot([x + w / 2] * 2, [c, yy], color=AQUA, lw=2.2, zorder=2)
        T(x + 10, yy + 6, show, linespacing=1.2, color=INK if ok else MUTE); mark(ax, x + 14, yy - hh / 2 + 7.5, "yes" if ok else "no", 3.6); T(x + 22, yy - hh / 2 + 7, "supported" if ok else v, weight="bold", color=BLUE if ok else "#b8480f")
    # answer
    left = n["unknown"] - n["selected"]; tot = n["certain"] + n["selected"] + left; T(2, 27, "Answer", weight="bold", size=9.5); T(2, 14, "each with evidence", color=MUTE); a0, aw = 104, W - 105
    for v, fc, ec, l, tc in ((n["certain"], BLUE, "none", f"{n['certain']} certain matches", "white"), (n["selected"], AQUA, "none", f"{n['selected']} added", "white"), (left, "white", "#9aa5b0", f"{left} left out", INK)): ww = aw * v / tot; panel(ax, a0 + 1, 9, ww - 2, 24, fc, ec, .9, 5, 3); T(a0 + ww / 2, 20.6, l, color=tc, weight="bold", ha="center", size=8.4); a0 += ww
    save(o, fig, "fig1_concept")


def domain(b, o):
    """Records of the request in the plane of pore size and void fraction; the text at the right is the legend."""
    k, df = o.case, o.x.df; zn, base, hid, sel, y = k["zn"], k["base"], k["hid"], k["sel"], k["y"]; px, py = df.PLD.to_numpy(), df.VF.to_numpy(); b.axvspan(5.9, 20, color=SKY, zorder=0, lw=0); b.axvline(5.9, color=BLUE, lw=.9, ls=(0, (4, 2)), zorder=1); n = k["n"]
    for m, fc, ec, s, z, l in ((base & ~hid & y, BLUE, "white", 13, 3, f"certain ({n['certain']})"), (sel, AQUA, "white", 20, 5, f"added ({n['selected']})"), (base & hid & ~sel, "white", MUTE, 13, 4, f"undecided ({n['unknown'] - n['selected']})"), (base & ~hid & ~y, "#9aa5b0", "none", 5, 2, "large pore, no OMS"), (zn & ~base, "#d3d9df", "none", 4, 1, "other zinc records")):
        b.scatter(px[m], py[m], s=s, fc=fc, ec=ec, lw=.35 if ec == "white" else .8, zorder=z); b.scatter([], [], s=max(s * 1.6, 14), fc=fc, ec=ec, lw=.9, label=l)
    b.set_xscale("log"); b.set_xlim(2.4, 20); b.set_ylim(.25, 1.0); b.set_xticks([3, 4, 6, 10, 20], ["3", "4", "6", "10", "20"]); b.set_yticks([.4, .6, .8, 1]); b.minorticks_off(); b.set_xlabel("Pore limiting diameter (Å)"); b.set_ylabel("Void fraction"); b.legend(loc="center left", bbox_to_anchor=(1.03, .5), labelspacing=.75, fontsize=7.5)


def network(ax, o, w, h):
    """Largest components of the provenance graph packed into a strip of w x h points."""
    df = o.x.df; P = G.provenance(df); lab = connected_components(P, directed=False)[1]; cnt = np.bincount(lab); rng = np.random.default_rng(4); big = np.argsort(-cnt, kind="stable")[:160]; cen, rad = [], []; oms = df.OMS.to_numpy(bool); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    for q in big:
        ix = np.flatnonzero(lab == q); A = P[ix][:, ix]; r = 4.9 * np.sqrt(len(ix))
        for t in np.arange(0, 900, .25):
            p_ = np.array([w / 2 + .5 * t * np.cos(t * 1.7), h / 2 + .5 * t * h / w * 1.6 * np.sin(t * 1.7)])
            if abs(p_[0] - w / 2) > w / 2 - r or abs(p_[1] - h / 2) > h / 2 - r: continue
            if all(np.hypot(*(p_ - c)) > r + s + 1.5 for c, s in zip(cen, rad)): break
        else: continue
        cen.append(p_); rad.append(r); L = p_ + layout(A, rng) * r * .86; B = A.tocoo()
        for i, j, v in zip(B.row, B.col, B.data):
            if i < j: ax.plot(*zip(L[i], L[j]), color="#c9d0d7" if len(ix) < 14 else "#dde2e7", lw=.25 + .1 * v, zorder=2)
        ax.scatter(L[:, 0], L[:, 1], s=10.5, fc=[BLUE if oms[i] else "white" for i in ix], ec=[BLUE if oms[i] else ORANGE for i in ix], lw=.8, zorder=3)
    for f, e, s in ((BLUE, BLUE, "open metal sites"), ("white", ORANGE, "none")): ax.scatter([], [], s=20, fc=f, ec=e, lw=1, label=s)


def bundle(ax, o, w, h):
    """Evidence bundle of the example record (left) and sentences checked against it (right); drawn in points."""
    import textwrap
    k, df = o.case, o.x.df; i = k["i"]; rec = C.record(df.iloc[i]); n_ = C._short(rec["id"]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); T = lambda x, y, s, **a: ax.text(x, y, s, **{"size": 7.2, "va": "center", "zorder": 10, **a}); m = 186
    panel(ax, .5, .5, m, h - 1, "white", "#c5cbd2", .9, 7); panel(ax, .5, h - 28.5, m, 28, MINT, r=7, z=2); T(9, h - 10, n_, weight="bold", size=9); T(9, h - 21.5, "added despite a missing entry" if k["sel"][i] else "left undecided", color=MUTE); T(m - 7, h - 10, f"p = {k['p']:.3f}", ha="right", weight="bold", size=7.8); T(m - 7, h - 21.5, f"score {k['mu']:.2f}", ha="right", color=MUTE)
    F_ = [("Metal", ", ".join(rec["metals"])), ("Pore limiting diameter", f"{rec['PLD']:.2f} Å"), ("Surface area", f"{rec['ASA']:,} m²/g"), ("Void fraction", f"{rec['VF']:.2f}"), ("Open metal sites", "not recorded")]
    for j, (a, v) in enumerate(F_): yy = h - 39 - 14.5 * j; T(9, yy, a, color=MUTE); T(88, yy, v, weight="bold" if j == 4 else "normal", color="#0b6f5e" if j == 4 else INK)
    g0 = np.array([160, h - 64]); ne = k["nb"]
    for t, (jd, yes, wt) in zip(np.linspace(np.pi / 2, 2.5 * np.pi, len(ne), endpoint=False), ne): q = g0 + 19 * np.array([np.cos(t), np.sin(t)]); ax.plot(*zip(g0, q), color="#8f99a3", lw=.6 + .5 * wt, zorder=2); ax.add_patch(Circle(q, 5, fc=BLUE if yes else "white", ec=BLUE if yes else ORANGE, lw=1.2, zorder=3))
    ax.add_patch(Circle(g0, 7, fc="white", ec=AQUA, lw=1.8, zorder=3)); T(*g0, "?", ha="center", weight="bold", color=AQUA)
    bad = C.corrupt(rec, "PLD", __import__("random").Random(1)); S = [f"The void fraction of {n_} is {rec['VF']}.", f"{n_} has a pore limiting diameter of {bad['PLD']} angstrom.", f"{n_} would capture carbon dioxide efficiently from flue gas.", f"{n_} has not been validated by DFT."]; g = 3; hh = (h - 3 * g) / 4
    for j, s in enumerate(S):
        v = C.check_sentence(s, [rec], rec)[0]; ok = v == "supported"; y0 = h - (j + 1) * hh - j * g; panel(ax, m + 10, y0, w - m - 10.5, hh, SKY if ok else PEACH, r=5, z=2); T(m + 18, y0 + hh / 2 - .3, next(t for t in (textwrap.fill(s, q) for q in range(18, 60)) if t.count("\n") < 2), linespacing=1.15); mark(ax, w - 56, y0 + hh / 2, "yes" if ok else "no", 3.8); T(w - 48, y0 + hh / 2 - .3, v, color=BLUE if ok else "#b8480f", weight="bold", size=7)


def ego(ax, df, i, nb, s0, s1, cut):
    """Provenance neighbourhood: distance to the centre falls with the number of shared reference-code letters."""
    ax.set_xlim(-178, 178); ax.set_ylim(-172, 152); ax.set_aspect("equal", adjustable="datalim"); ref = df.refcode[i][:6]; rad = {4.: 48, 2.: 72, 1.: 104}; rings = sorted({rad[w] for _, w, _ in nb} | {72, 104}, reverse=True); cy = 24
    for R, c in zip(rings, ("#f3faf8", "#e1f5ef", "#cdeee4")): ax.add_patch(Circle((0, cy), R + 17, fc=c, ec="none", zorder=1)); ax.add_patch(Circle((0, cy), R, fc="none", ec=mix(AQUA, .35), lw=.7, ls=(0, (2, 2.5)), zorder=2))
    nb = sorted(nb, key=lambda t: (t[1], t[0])); th = np.linspace(np.pi * 5 / 6, np.pi * 5 / 6 - 2 * np.pi, len(nb), endpoint=False)
    for t, (j, w, yes) in zip(th, nb):
        q = np.array([rad[w] * np.cos(t), cy + rad[w] * np.sin(t)]); d = q - [0, cy]; n = np.array([-d[1], d[0]]) / np.hypot(*d); u = np.linspace(0, 1, 40)[:, None]; B = (1 - u) ** 2 * np.array([0, cy]) + 2 * u * (1 - u) * ([0, cy] + d / 2 + 11 * n) + u ** 2 * q
        for a in range(39): ax.plot(B[a:a + 2, 0], B[a:a + 2, 1], color=tuple((1 - a / 38) * np.array(plt.matplotlib.colors.to_rgb(AQUA)) + a / 38 * np.array(plt.matplotlib.colors.to_rgb(BLUE if yes else ORANGE))), lw={1.: 2., 2.: 3.6, 4.: 5.2}[w], solid_capstyle="round", zorder=3)
        ball(ax, *q, 12.5, BLUE if yes else ORANGE, z=6); T = ", ".join(df.metals[j]); ax.text(*(q - [0, .6]), T, color="white", weight="bold", size=7 if len(T) < 3 else 5, ha="center", va="center", zorder=9)
        rj = str(df.refcode[j]); m = {1.: 4, 2.: 5, 4.: 6}[w]; yt = q[1] - 21 if q[1] < cy + 5 else q[1] + 34; x0 = q[0] - 23
        a0 = ax.text(x0, yt, rj[:m], color=INK, weight="bold", size=7.6, va="center", zorder=9); ax.annotate(rj[m:], xy=(1, 0), xycoords=a0, xytext=(.3, 0), textcoords="offset points", color="#a3acb5", weight="bold", size=7.6, va="bottom", zorder=9)
        ax.text(x0, yt - 13.5, f"{df.PLD[j]:.1f} Å, " + ("OMS" if yes else "no OMS"), size=6.4, color=MUTE, va="center", zorder=8, bbox=dict(fc="#f0f9f6", ec="none", pad=.6))
    for w, l in ((1., "4 letters shared"), (2., "5 letters shared"), (4., "same code")):
        if rad[w] in rings: ax.text(0, cy + rad[w], l, size=6, color="#2b8f78", ha="center", va="center", zorder=4, bbox=dict(fc="#eaf7f3", ec="none", pad=1.2))
    for R, a in ((27, .16), (23, .3)): ax.add_patch(Circle((0, cy), R, fc=AQUA, ec="none", alpha=a, zorder=5))
    ball(ax, 0, cy, 19, AQUA, z=6); ax.text(0, cy - .6, ", ".join(df.metals[i]), color="white", weight="bold", size=9.5, ha="center", va="center", zorder=9); ax.text(0, cy + 46, ref, weight="bold", size=9, ha="center", va="center", zorder=9); ax.text(0, cy + 33, "OMS missing", size=6.4, color="#0b6f5e", ha="center", va="center", zorder=9)
    lo = 0. if min(s0, s1, 1 if cut is None else cut) < .5 else .5; x = lambda v: -88 + 250 * (v - lo) / (1 - lo); yb = -136
    ax.add_patch(FancyBboxPatch((x(lo), yb - 3.5), 250, 7, boxstyle="round,pad=0,rounding_size=3.5", fc="#edf0f3", ec="none", zorder=2)); a, b = sorted((s0, s1)); ax.add_patch(Rectangle((x(a), yb - 3.5), x(b) - x(a), 7, fc=mix(AQUA, .45), ec="none", zorder=3))
    ball(ax, x(s0), yb, 6.2, "#7f8a95", z=5); ball(ax, x(s1), yb, 7.6, AQUA, z=6)
    ax.text(x(s0) + 6, yb + 16, f"descriptors only  {s0:.2f}", size=6.8, color=MUTE, ha="right", va="center"); ax.text(x(s1) + 9, yb - 17, f"with provenance  {s1:.2f}", size=7.4, weight="bold", color="#0b6f5e", ha="right", va="center")
    ax.text(x(lo), yb - 14, f"{lo:g}", size=6, color=MUTE, ha="center", va="center"); ax.text(x(1), yb + 14, "1", size=6, color=MUTE, ha="center", va="center")
    if cut is not None: ax.plot([x(cut)] * 2, [yb - 8, yb + 8], color=INK, lw=1.2, zorder=4); ax.text(x(cut), yb + 16, "cut", size=6.4, ha="center", va="center")
    ax.text(-172, yb, "Probability\nof OMS", size=6.8, va="center", linespacing=1.2)
