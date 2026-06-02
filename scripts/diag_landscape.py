"""Діагностика: яка форма ландшафту n_iter(m) і чи m* передбачуваний.

Гіпотеза A: мінімум пологий/шумний -> m* непередбачуваний -> AI безсилий,
            відповідь = онлайн-пошук (BayesOpt).
Гіпотеза B: мінімум гострий і стабільний -> m* передбачуваний -> треба кращі
            ознаки, ML можна врятувати.
"""
import numpy as np
from mcf_rl.generator import load_corpus
from mcf_rl.oracle import load_oracle

_OUT = []


def _p(s=""):
    _OUT.append(str(s))


oracle = load_oracle("data/oracle.npz")
d = np.load("data/oracle.npz")
grids = d["grids"]
gm = d["grid_m"]
PEN = 250
N = grids.shape[0]

sharp, depth, argmins = [], [], []
for i in range(N):
    col = grids[i][:, 0].astype(float)
    col[col >= PEN] = np.nan
    if np.isfinite(col).sum() < 3:
        continue
    mn = np.nanmin(col)
    md = np.nanmedian(col)
    sharp.append(int(np.nansum(col <= mn + 1)))
    depth.append((md - mn) / mn if mn > 0 else 0.0)
    argmins.append(gm[np.nanargmin(col)])

sharp = np.array(sharp)
depth = np.array(depth)
argmins = np.array(argmins)

_p("=== Форма кривої n_iter(m) (k фіксований, бо не впливає) ===")
_p(f"Ширина майже-опт плато (m-точок у межах opt+1): "
   f"median={np.median(sharp):.1f} з {len(gm)} точок осі")
_p(f"Відносна глибина (median-min)/min: "
   f"median={np.median(depth):.2f}  p90={np.percentile(depth, 90):.2f}")
_p(f"argmin m*: mean={argmins.mean():.1f} std={argmins.std():.1f} "
   f"min={argmins.min():.0f} max={argmins.max():.0f}")

edge = int(np.sum((argmins <= gm[0] + 1) | (argmins >= gm[-1] - 1)))
_p(f"argmin на КРАЮ сітки m: {edge}/{len(argmins)} = "
   f"{100*edge/len(argmins):.0f}%")

_p("\nГістограма де лежить оптимум m*:")
bins = [-30, -20, -10, -2, 2, 10, 20, 30, 40, 51]
h, edges = np.histogram(argmins, bins=bins)
hmax = max(h.max(), 1)
for c, a, b in zip(h, edges[:-1], edges[1:]):
    _p(f"  m*[{a:+.0f},{b:+.0f}): {c:4d}  {'#' * int(60 * c / hmax)}")

# Стабільність оптимуму: чи близькі сусідні інстанси за ознаками мають
# близький m*? Уже знаємо corr(feat,m*)~0, тож перевіримо ще варіант:
# наскільки m* "детермінований" — частка дисперсії n*, яку пояснює вибір m.
_p("\n=== Чи варто взагалі вибирати m? ===")
n_at_fixed = []  # n_iter при Original m=27 (найближчий вузол)
j27 = int(np.argmin(np.abs(gm - 27)))
for i in range(N):
    col = grids[i][:, 0].astype(float)
    col[col >= PEN] = np.nan
    if not np.isfinite(col[j27]):
        continue
    mn = np.nanmin(col)
    n_at_fixed.append((col[j27], mn))
n_at_fixed = np.array(n_at_fixed)
ratio = n_at_fixed[:, 0] / n_at_fixed[:, 1]
_p(f"n_iter(m=27) / n_iter(оптимум): median={np.median(ratio):.2f} "
   f"p90={np.percentile(ratio, 90):.2f}")
_p(f"Тобто фіксований m=27 коштує ~{100*(np.median(ratio)-1):.0f}% зайвих "
   f"ітерацій (медіана) vs ідеальний вибір.")

text = "\n".join(_OUT)
with open("logs/diag_landscape_result.txt", "w", encoding="utf-8") as f:
    f.write(text + "\n")
try:
    print(text)
except UnicodeEncodeError:
    pass
