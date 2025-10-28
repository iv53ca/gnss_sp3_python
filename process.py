from __future__ import annotations

import argparse
from pathlib import Path
from datetime import timedelta
import numpy as np
import matplotlib.pyplot as plt

# Достаём готовый модуль
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from gnss_sp3 import SP3Dataset, barycentric_weights, barycentric_eval  # type: ignore

# Параметры WGS-84 для отрисовки сферы
WGS84_A = 6378137.0  # экваториальный радиус, м

def plot_trajectory_on_sphere(R_m: np.ndarray, out_path: Path) -> None:
    """
    Cфера Земли и орбита в ECEF.
    """
    # Сетка сферы
    u = np.linspace(0, 2*np.pi, 100)
    v = np.linspace(0, np.pi, 50)
    xs = WGS84_A * np.outer(np.cos(u), np.sin(v))
    ys = WGS84_A * np.outer(np.sin(u), np.sin(v))
    zs = WGS84_A * np.outer(np.ones_like(u), np.cos(v))

    # Фигура 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Земля
    ax.plot_surface(xs, ys, zs, linewidth=0, alpha=0.2)

    # Траектория
    ax.plot(R_m[:, 0], R_m[:, 1], R_m[:, 2])

    ranges = np.array([np.ptp(R_m[:, 0]), np.ptp(R_m[:, 1]), np.ptp(R_m[:, 2])], dtype=float)
    max_range = float(np.max(ranges)) if ranges.size else 1.0
    if not np.isfinite(max_range) or max_range == 0.0:
        # защита от вырожденных случаев
        max_range = float(WGS84_A) * 0.1

    Xc = float((np.max(R_m[:, 0]) + np.min(R_m[:, 0])) / 2.0)
    Yc = float((np.max(R_m[:, 1]) + np.min(R_m[:, 1])) / 2.0)
    Zc = float((np.max(R_m[:, 2]) + np.min(R_m[:, 2])) / 2.0)

    scale = 0.6 * max_range
    ax.set_xlim(Xc - scale, Xc + scale)
    ax.set_ylim(Yc - scale, Yc + scale)
    ax.set_zlim(Zc - scale, Zc + scale)

    ax.set_title("Trajectory on Earth sphere (ECEF)")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def five_point_central_diff(r_nodes: np.ndarray, dt: float) -> np.ndarray:
    """
    5-точечная центральная разность для скорости (O(dt^4)):
    v_i = ( -r_{i+2} + 8 r_{i+1} - 8 r_{i-1} + r_{i-2} ) / (12*dt)
    Возвращает массив скоростей для индексов i=2..N-3 (где формула применима).
    """
    N = r_nodes.shape[0]
    if N < 5:
        raise ValueError("Не хватает узлов для 5-точечной центральной разности (нужно ≥ 5).")
    idx = np.arange(2, N-2)
    v = (-r_nodes[idx+2] + 8*r_nodes[idx+1] - 8*r_nodes[idx-1] + r_nodes[idx-2]) / (12.0*dt)
    return v  # shape (N-4, 3)


# Основной расчёт и графики
def main():
    ap = argparse.ArgumentParser(description="Графики и метрики по SP3 с использованием gnss_sp3.py.")
    ap.add_argument("sp3", type=Path, help="Путь к файлу SP3")
    ap.add_argument("--sat", type=str, default=None, help="ID спутника. Если не задан — возьмём первый из файла.")
    ap.add_argument("--order", type=int, default=9, help="Степень полинома (используется order+1 узлов). По умолчанию 9.")
    ap.add_argument("--step", type=float, default=300.0, help="Шаг выборки для траектории/скорости (сек). По умолчанию 300.")
    args = ap.parse_args()

    sp3_path: Path = args.sp3
    if not sp3_path.exists():
        raise FileNotFoundError(sp3_path)

    out_dir = sp3_path.parent
    order = int(args.order)
    step = float(args.step)

    # 1) Загружаем SP3
    ds = SP3Dataset.from_file(str(sp3_path))  # по умолчанию km/us -> СИ

    # 2) Выбираем спутник
    sat = args.sat if args.sat else sorted(ds.sats.keys())[0]
    if sat not in ds.sats:
        raise KeyError(f"Нет спутника {sat} в {sp3_path.name}. Доступно: {sorted(ds.sats.keys())[:8]} ...")

    series = ds.sats[sat]
    dt_nom = series.dt_nominal

    # 3) Защитный интервал для равномерной ошибки (симметричное окно внутри суток)
    guard = ds.guard_interval(sat, order)
    t0_safe = float(series.t_s[0]) + guard
    t1_safe = float(series.t_s[-1]) - guard
    if not (t1_safe > t0_safe):
        raise RuntimeError("Слишком узкий интервал после применения guard — уменьшите order.")

    # 4) Безопасный интервал для интерполяции (траектория и скорость)
    times = np.arange(t0_safe, t1_safe + 0.1, step, dtype=float)

    R = np.empty((times.size, 3), dtype=float)
    V = np.empty((times.size, 3), dtype=float)
    for i, s in enumerate(times):
        t = ds.day_utc + timedelta(seconds=float(s))
        # Интерполяция Лагранжа и аналитическая производная
        st = ds.state(sat, t, order=order)
        R[i] = st["r_m"]
        V[i] = st["v_mps"]

    speed_interp = np.linalg.norm(V, axis=1)

    # 5) Построить траекторию на сфере
    traj_img = out_dir / "trajectory_on_sphere.png"
    plot_trajectory_on_sphere(R, traj_img)

    # 6) График скорости по интерполяции
    # Время отнесём к началу безопасного интервала.
    fig = plt.figure()
    plt.plot(times - times[0], speed_interp)
    plt.title(f"{sat} — speed from Lagrange derivative")
    plt.xlabel("Time since safe-start [s]")
    plt.ylabel("|v| [m/s]")
    plt.tight_layout()
    speed_img = out_dir / "speed_interp.png"
    fig.savefig(speed_img)
    plt.close(fig)

    # 7) Оценка качества интерполяции траектории: LOO на узлах SP3
    # Для каждого узла внутри окна выкидываем сам узел и интерполируем из соседей.
    window_n = order + 1
    half = window_n // 2

    t_nodes = series.t_s.copy()
    r_nodes = series.r_m.copy()
    N = t_nodes.size

    loo_times = []
    loo_errs = []

    for i in range(half, N - half):
        t_i = float(t_nodes[i])
        # Гарантируем, что сам узел внутри глобального safe-интервала
        if not (t0_safe <= t_i <= t1_safe):
            continue
        # Окно из (order+1) узлов вокруг i
        idx_win = np.arange(i - half, i + half + 1)
        # LOO: удаляем середину окна (сам узел i)
        idx_use = np.delete(idx_win, half)
        x_nodes = t_nodes[idx_use]
        w = barycentric_weights(x_nodes)

        # Интерполируем r(t_i) отдельно по x,y,z
        r_hat = np.array([
            barycentric_eval(x_nodes, r_nodes[idx_use, k], w, t_i) for k in range(3)
        ])
        err = float(np.linalg.norm(r_hat - r_nodes[i]))
        loo_times.append(t_i)
        loo_errs.append(err)

    loo_times = np.array(loo_times, dtype=float)
    loo_errs = np.array(loo_errs, dtype=float)

    # 8) Доказательство равномерности ошибки интерполятора: график ошибки от времени
    # и численные метрики по ранней/средней/поздней трети интервала.
    fig = plt.figure()
    plt.plot(loo_times - loo_times[0], loo_errs)
    plt.title(f"{sat} — LOO position error vs time")
    plt.xlabel("Time since safe-start [s]")
    plt.ylabel("‖Δr‖ [m]")
    plt.tight_layout()
    err_img = out_dir / "position_error_vs_time.png"
    fig.savefig(err_img)
    plt.close(fig)

    # Метрики позиции
    pos_rms = float(np.sqrt(np.mean(loo_errs**2))) if loo_errs.size else float("nan")
    pos_mean = float(np.mean(loo_errs)) if loo_errs.size else float("nan")
    pos_max = float(np.max(loo_errs)) if loo_errs.size else float("nan")

    # Равномерность: разобьём на трети
    early_rms = mid_rms = late_rms = None
    if loo_errs.size >= 9:
        k_third = loo_errs.size // 3
        early = loo_errs[:k_third]
        mid = loo_errs[k_third:2*k_third]
        late = loo_errs[2*k_third:3*k_third]
        early_rms = float(np.sqrt(np.mean(early**2)))
        mid_rms = float(np.sqrt(np.mean(mid**2)))
        late_rms = float(np.sqrt(np.mean(late**2)))

    # 9) Оценка «метода скорости»: сравнение |v| по интерполяции с «родной» скоростью
    # В этом файле нет V-строк, поэтому берём стандартную 5-точечную центральную разность по узлам SP3.
    # Это O(Δt^4) и традиционный эталон для равномерной сетки.
    dts = np.diff(t_nodes)
    dt_median = float(np.median(dts)) if dts.size else float("nan")

    if N >= 5:
        v_native = five_point_central_diff(r_nodes, dt_median)          # индексы 2..N-3
        t_native = t_nodes[2:N-2]
        mask_safe = (t_native >= t0_safe) & (t_native <= t1_safe)
        t_native_safe = t_native[mask_safe]

        # Скорость по интерполяции в те же моменты
        v_interp_safe = np.empty((t_native_safe.size, 3), dtype=float)
        for k, s in enumerate(t_native_safe):
            t = ds.day_utc + timedelta(seconds=float(s))
            st = ds.state(sat, t, order=order)
            v_interp_safe[k] = st["v_mps"]

        # Согласие по модулю скорости
        speed_native = np.linalg.norm(v_native[mask_safe], axis=1)
        speed_interp_same = np.linalg.norm(v_interp_safe, axis=1)
        dv = speed_interp_same - speed_native
        vel_rms = float(np.sqrt(np.mean(dv**2))) if dv.size else float("nan")
        vel_mean = float(np.mean(dv)) if dv.size else float("nan")
        vel_max = float(np.max(np.abs(dv))) if dv.size else float("nan")
        vel_samples = int(dv.size)
    else:
        vel_rms = vel_mean = vel_max = float("nan")
        vel_samples = 0

    # 10) Отчёт с метриками
    report = out_dir / "quality_report.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"SP3: {sp3_path.name}\n")
        f.write(f"Satellite: {sat}\n")
        f.write(f"Order (degree): {order}\n")
        f.write(f"Native dt [s]: {dt_nom}\n")
        f.write(f"Guard [s]: {guard}\n")
        f.write(f"Safe interval [s-of-day]: [{t0_safe:.1f}, {t1_safe:.1f}]\n")
        f.write("\n--- LOO position error (meters) ---\n")
        f.write(f"samples: {loo_errs.size}\n")
        f.write(f"RMS: {pos_rms:.6f}\nMean: {pos_mean:.6f}\nMax: {pos_max:.6f}\n")
        if early_rms is not None:
            f.write(f"Early RMS: {early_rms:.6f} | Mid RMS: {mid_rms:.6f} | Late RMS: {late_rms:.6f}\n")
            f.write("Комментарий: близость RMS по третям суток подтверждает равномерность ошибки внутри guard.\n")
        f.write("\n--- Speed method agreement (|v|, m/s) ---\n")
        f.write("Интерполяционная скорость берётся как аналитическая производная лагранжевого интерполянта.\n")
        f.write("Эталонная скорость — 5-точечная центральная разность по позициям SP3 (O(Δt^4)).\n")
        f.write(f"samples: {vel_samples}\n")
        f.write(f"RMS(|v_interp|-|v_native|): {vel_rms:.6f}\n")
        f.write(f"Mean diff: {vel_mean:.6f}\n")
        f.write(f"Max |diff|: {vel_max:.6f}\n")

    print("Saved:")
    print("  ", traj_img)
    print("  ", speed_img)
    print("  ", err_img)
    print("  ", report)

if __name__ == "__main__":
    main()