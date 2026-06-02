"""Чи стане m* передбачуваним зі СПЕКТРАЛЬНИХ ознак ітераційного оператора?

Ідея: збіжність МГЛД керується спектром оператора, що з'являється у
P = (m+1)A_1 + A_2 X (k скорочується). Швидкість залежить від власних
чисел добутків типу A_1^{-1} A_2, A_1^{-1} A_0 тощо. Перевіримо, чи ці
величини (обчислювані ЛИШЕ з A_0..A_3, без знання розв'язку) корелюють з m*.

Якщо макс |corr| помітно зросте проти базових 0.076 — ML можна врятувати.
"""
import numpy as np
from mcf_rl.generator import load_corpus
from mcf_rl.oracle import load_oracle


def spectral_features(A0, A1, A2, A3):
    feats = {}
    eps = 1e-12

    def safe_inv(M):
        try:
            return np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(M)

    A1i = safe_inv(A1)
    A2i = safe_inv(A2)

    # Спектральні радіуси / власні числа ключових добутків
    for name, M in [
        ("A1i_A0", A1i @ A0),
        ("A1i_A2", A1i @ A2),
        ("A1i_A3", A1i @ A3),
        ("A2i_A1", A2i @ A1),
        ("A2i_A3", A2i @ A3),
        ("A1i_A0A0", A1i @ A0 @ A0),
    ]:
        ev = np.linalg.eigvals(M)
        ab = np.abs(ev)
        feats[f"{name}_specrad"] = float(ab.max())
        feats[f"{name}_specmin"] = float(ab.min())
        feats[f"{name}_resum"] = float(np.sum(np.real(ev)))
        feats[f"{name}_immax"] = float(np.abs(np.imag(ev)).max())

    # Узагальнені власні числа пучка (A2, A1): det(A2 - lam A1)=0
    try:
        gev = np.linalg.eigvals(safe_inv(A1) @ A2)
        feats["gen_A2A1_absmax"] = float(np.abs(gev).max())
        feats["gen_A2A1_absmean"] = float(np.abs(gev).mean())
    except Exception:
        feats["gen_A2A1_absmax"] = 0.0
        feats["gen_A2A1_absmean"] = 0.0

    # Логарифми норм-відношень (масштаб коефіцієнтів)
    n0 = np.linalg.norm(A0); n1 = np.linalg.norm(A1)
    n2 = np.linalg.norm(A2); n3 = np.linalg.norm(A3)
    feats["log_n0_n1"] = float(np.log10((n0 + eps) / (n1 + eps)))
    feats["log_n2_n1"] = float(np.log10((n2 + eps) / (n1 + eps)))
    feats["log_n3_n1"] = float(np.log10((n3 + eps) / (n1 + eps)))
    feats["log_n3_n2"] = float(np.log10((n3 + eps) / (n2 + eps)))
    return feats


def main():
    out_lines = []

    def log(s=""):
        out_lines.append(str(s))

    insts = load_corpus("data/corpus.npz")
    oracle = load_oracle("data/oracle.npz")
    m = np.array([r.m_star for r in oracle])

    rows = [spectral_features(it.A0, it.A1, it.A2, it.A3) for it in insts]
    names = list(rows[0].keys())
    F = np.array([[r[n] for n in names] for r in rows], dtype=float)
    # чистимо нескінченності
    F[~np.isfinite(F)] = 0.0

    log(f"Інстансів: {len(insts)}   нових спектральних ознак: {len(names)}")
    log("\n=== |corr(spectral_feature, m*)| (топ-15) ===")
    cors = []
    for j, nm in enumerate(names):
        if np.std(F[:, j]) < 1e-12:
            cors.append((nm, 0.0)); continue
        c = np.corrcoef(F[:, j], m)[0, 1]
        cors.append((nm, c if np.isfinite(c) else 0.0))
    cors.sort(key=lambda t: -abs(t[1]))
    for nm, c in cors[:15]:
        log(f"  {nm:22s}  corr={c:+.3f}")
    log(f"\nМакс |corr| спектральних = {max(abs(c) for _, c in cors):.3f}")
    log("Базовий макс |corr| (норми/власні окремих матриць) = 0.076")

    # Лінійна R^2: чи разом усі спектральні ознаки пояснюють m*?
    from numpy.linalg import lstsq
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-12)
    Fz = np.column_stack([Fz, np.ones(len(Fz))])
    coef, *_ = lstsq(Fz, m, rcond=None)
    pred = Fz @ coef
    ss_res = np.sum((m - pred) ** 2)
    ss_tot = np.sum((m - m.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    log(f"\nЛінійна регресія m* ~ всі спектральні ознаки:  R^2 = {r2:.3f}")

    # Нелінійна перевірка: RandomForest (чи є будь-який сигнал?)
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0)
        scores = cross_val_score(rf, F, m, cv=5, scoring="r2")
        log(f"RandomForest m* ~ спектральні ознаки:  CV R^2 = "
            f"{scores.mean():.3f} +/- {scores.std():.3f}")
    except Exception as e:
        log(f"(RF пропущено: {e})")

    text = "\n".join(out_lines)
    with open("logs/diag_spectral_result.txt", "w", encoding="utf-8") as f:
        f.write(text)
    try:
        print(text)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
