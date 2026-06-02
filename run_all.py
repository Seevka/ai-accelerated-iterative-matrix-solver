"""Майстер-скрипт: запускає весь pipeline по черзі.

Кожен крок ідемпотентний — пропускається, якщо артефакт вже є.
Для повного перепрогону видаліть data/, models/, results/, figures/.

Використання:
    python run_all.py                  # повний прогон
    python run_all.py --skip rl        # без SAC
    python run_all.py --only experiments
    python run_all.py --steps gen_corpus,oracle
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Callable, List, Tuple


class _Tee:
    """Дублює stdout у файл — для повного логу прогону."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()

# Важливо для Windows + numpy/MKL: одна нитка BLAS на процес.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONPATH", os.path.dirname(os.path.abspath(__file__)))


# Кожен крок: (ім'я, перевірка-пропуск, функція)
def _exists(*paths) -> bool:
    return all(os.path.exists(p) for p in paths)


def step_repro_test():
    print("[repro_test] перевіряємо рефакторинг солвера...")
    from tests.test_repro import test_repro_iterations_match, test_solver_returns_finite
    test_repro_iterations_match()
    test_solver_returns_finite()
    print("[repro_test] OK")


def step_gen_corpus():
    if _exists("data/corpus.npz", "data/corpus_ood.npz"):
        print("[gen_corpus] data/corpus.npz та corpus_ood.npz вже є — пропуск")
        return
    print("[gen_corpus] генеруємо корпуси...")
    from scripts.gen_corpus import main as gen_main
    gen_main()


def step_oracle():
    if _exists("data/oracle.npz", "data/oracle_ood.npz"):
        print("[oracle] data/oracle*.npz вже є — пропуск")
        return
    print("[oracle] обчислюємо оракул (це найдовше: ~1 год)...")
    from scripts.run_oracle import main as oracle_main
    oracle_main()


def step_train_surrogate():
    if _exists("models/surrogate.pt", "data/splits.npz"):
        print("[train_surrogate] models/surrogate.pt вже є — пропуск")
        return
    print("[train_surrogate] навчаємо MLP-сурогат...")
    from scripts.train_surrogate import main as surr_main
    surr_main()


def step_train_rl():
    if _exists("models/sac_final.zip") or _exists("models/best_model.zip"):
        print("[train_rl] SAC-модель вже є — пропуск")
        return
    print("[train_rl] навчаємо SAC...")
    from scripts.train_rl import main as rl_main
    rl_main()


def step_experiments():
    if _exists("results/E2_summary.csv"):
        print("[experiments] results/E2_summary.csv вже є — пропуск")
        return
    print("[experiments] запускаємо E1-E13...")
    from scripts.run_experiments import main as exp_main
    exp_main()


def step_plots():
    print("[plots] будуємо графіки...")
    from scripts.make_plots import main as plot_main
    plot_main()


def step_search_mk_nonzero():
    if _exists("results/E12_summary.csv"):
        print("[search_mk_nonzero] results/E12_summary.csv вже є — пропуск")
        return
    print("[search_mk_nonzero] E12: 2D-пошук (m, k) за ненульового X0...")
    from scripts.search_mk_nonzero import main as e12_main
    e12_main()


def step_corpus_scale():
    if _exists("results/E13_corpus_scale.csv"):
        print("[corpus_scale] results/E13_corpus_scale.csv вже є — пропуск")
        return
    print("[corpus_scale] E13: масштаб корпусу проти інстансу статті...")
    from scripts.corpus_scale import main as e13_main
    e13_main()


def step_time_tradeoff():
    if _exists("results/E11_time_tradeoff.csv"):
        print("[time_tradeoff] results/E11_time_tradeoff.csv вже є — пропуск")
        return
    print("[time_tradeoff] E11: компроміс ітерації vs час вибору...")
    from scripts.time_tradeoff import main as e11_main
    e11_main()


def step_analyze():
    print("[analyze] будуємо звіт report.md...")
    from scripts.analyze import main as an_main
    an_main()


STEPS: List[Tuple[str, Callable]] = [
    ("repro_test",       step_repro_test),
    ("gen_corpus",       step_gen_corpus),
    ("oracle",           step_oracle),
    ("train_surrogate",  step_train_surrogate),
    ("train_rl",         step_train_rl),
    ("experiments",      step_experiments),
    ("time_tradeoff",    step_time_tradeoff),
    ("search_mk_nonzero", step_search_mk_nonzero),
    ("corpus_scale",     step_corpus_scale),
    ("plots",            step_plots),
    ("analyze",          step_analyze),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="",
                    help="кома-розділені кроки для пропуску")
    ap.add_argument("--only", default="",
                    help="запустити лише ці кроки")
    ap.add_argument("--steps", default="",
                    help="синонім --only")
    args = ap.parse_args()

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    only_arg = args.only or args.steps
    only = {s.strip() for s in only_arg.split(",") if s.strip()}

    selected = [s for s in STEPS if (not only or s[0] in only) and s[0] not in skip]

    # Гарантуємо наявність усіх вихідних тек заздалегідь, щоб жоден крок
    # не падав через відсутній каталог.
    for d in ("data", "models", "results", "figures", "logs"):
        os.makedirs(d, exist_ok=True)
    log_path = os.path.join(
        "logs", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    print("=" * 70)
    print(f"Запуск pipeline. Кроки: {[s[0] for s in selected]}")
    print(f"Лог: {log_path}")
    print("=" * 70)

    # Кроки, збій яких НЕ повинен зупиняти збір решти даних (необов'язкові
    # для основних результатів). Решта кроків при збої зупиняють прогін.
    soft_fail = {"train_rl"}

    t_total = time.time()
    failures: List[Tuple[str, str]] = []
    for name, fn in selected:
        t0 = time.time()
        print(f"\n>>> [{name}] старт")
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"<<< [{name}] ПОМИЛКА: {e}")
            traceback.print_exc()
            failures.append((name, str(e)))
            if name in soft_fail:
                print(f"<<< [{name}] необов'язковий — продовжуємо без нього")
                continue
            raise
        print(f"<<< [{name}] готово за {(time.time()-t0)/60:.2f} хв")

    print(f"\n=== Pipeline завершено за {(time.time()-t_total)/60:.1f} хв ===")
    if failures:
        print("Кроки зі збоями (необов'язкові):")
        for n, e in failures:
            print(f"  - {n}: {e}")
    print("Результати: results/    Графіки: figures/    Моделі: models/")


if __name__ == "__main__":
    sys.exit(main())
