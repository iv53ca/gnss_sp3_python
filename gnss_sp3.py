from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
import math
import numpy as np
import re
from pathlib import Path

def _to_seconds_of_day(dt: datetime) -> float:
    """Возвращает количество секунд с начала суток для UTC-времени."""
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware (UTC).")
    dt_utc = dt.astimezone(timezone.utc)
    midnight = dt_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    return (dt_utc - midnight).total_seconds()


def _parse_epoch_line(line: str) -> datetime:
    """Разбирает строку эпохи SP3, начинающуюся с '*', в UTC-datetime."""
    parts = line[1:].strip().split()
    if len(parts) < 6:
        raise ValueError(f"Malformed epoch line: {line!r}")
    year, mon, day, hh, mm = map(int, parts[:5])
    ss = float(parts[5])
    sec = int(ss)
    usec = int(round((ss - sec) * 1_000_000))
    return datetime(year, mon, day, hh, mm, sec, usec, tzinfo=timezone.utc)


def _unit_scale(value: float, kind: str) -> float:
    """Возвращает множитель перевода в СИ для заданной единицы измерения."""
    kind = kind.lower()
    if kind in ("m", "meter", "meters"):
        return 1.0
    if kind in ("km", "kilometer", "kilometers"):
        return 1000.0
    if kind in ("cm", "centimeter", "centimeters"):
        return 0.01
    if kind in ("mm", "millimeter", "millimeters"):
        return 0.001
    if kind in ("s", "sec", "second", "seconds"):
        return 1.0
    if kind in ("ms", "millisecond", "milliseconds"):
        return 1e-3
    if kind in ("us", "microsecond", "microseconds"):
        return 1e-6
    if kind in ("ns", "nanosecond", "nanoseconds"):
        return 1e-9
    raise ValueError(f"Unknown unit: {kind}")


# Парсер

@dataclass
class SP3SatelliteSeries:
    """Временной ряд одного спутника (время, координаты, часы)."""
    t_s: np.ndarray # секунды суток (UTC)
    r_m: np.ndarray # координаты (N,3) в метрах
    clk_s: np.ndarray # смещение часов (N,) в секундах

    @property
    def dt_nominal(self) -> float:
        """Возвращает медианный шаг дискретизации в секундах."""
        if len(self.t_s) < 2:
            return math.nan
        return float(np.median(np.diff(self.t_s)))


@dataclass
class SP3Dataset:
    """SP3-набор за сутки с наборами рядов по спутникам."""
    day_utc: datetime # полуночь UTC этих суток
    sats: Dict[str, SP3SatelliteSeries] # sat_id -> серия

    @classmethod
    def from_file(cls, path: str | Path, pos_unit: str = "km", clk_unit: str = "us") -> "SP3Dataset":
        """Читает SP3-файл и возвращает набор рядов в СИ-единицах."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)

        pos_scale = _unit_scale(1.0, pos_unit)
        clk_scale = _unit_scale(1.0, clk_unit)

        current_epoch: Optional[datetime] = None
        series: Dict[str, List[Tuple[float, np.ndarray, float]]] = {}
        day_midnight: Optional[datetime] = None

        # Регулярка для строк 'P' (позиции и часы)
        P_LINE = re.compile(r"^P(\S+)\s+([\-0-9.Ee]+)\s+([\-0-9.Ee]+)\s+([\-0-9.Ee]+)\s+([\-0-9.Ee]+)")

        with p.open("rt", encoding="utf-8", errors="replace") as f:
            for raw in f:
                if not raw:
                    continue
                c = raw[0]
                if c == '*':
                    current_epoch = _parse_epoch_line(raw)
                    if day_midnight is None:
                        # Фиксируем полночь суток по первой эпохе
                        dm = current_epoch.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
                        day_midnight = dm
                    continue
                if c == 'P':
                    if current_epoch is None:
                        # Некоторые SP3 могут начинаться с P без '*', пропускаем такие строки
                        continue
                    m = P_LINE.match(raw)
                    if not m:
                        # Запасной разбор через split
                        parts = raw.split()
                        if len(parts) < 5:
                            continue
                        tag = parts[0]          # например, PG01 / GC23 / ...
                        sat = tag[1:]           # оставляем system+PRN, например "G01"
                        try:
                            x, y, z, clk = map(float, parts[1:5])
                        except ValueError:
                            continue
                    else:
                        tag, xs, ys, zs, cs = m.groups()
                        sat = tag
                        x, y, z, clk = float(xs), float(ys), float(zs), float(cs)

                    # Пропускаем очевидные пропуски
                    if any(abs(val) > 1e8 for val in (x, y, z)) or abs(clk) > 1e8:
                        continue

                    # В СИ-единицы
                    r = np.array([x, y, z], dtype=float) * pos_scale
                    cb = float(clk) * clk_scale
                    t = _to_seconds_of_day(current_epoch)

                    series.setdefault(sat, []).append((t, r, cb))

        if day_midnight is None:
            raise ValueError("No epoch lines found in SP3.")

        sats: Dict[str, SP3SatelliteSeries] = {}
        for sat, rows in series.items():
            rows.sort(key=lambda tup: tup[0])
            t_s = np.array([t for t, _, _ in rows], dtype=float)
            r_m = np.stack([r for _, r, _ in rows], axis=0)
            clk_s = np.array([c for _, _, c in rows], dtype=float)
            sats[sat] = SP3SatelliteSeries(t_s=t_s, r_m=r_m, clk_s=clk_s)

        return cls(day_utc=day_midnight, sats=sats)

    # Интерполяция

    def guard_interval(self, sat: str, order: int) -> float:
        """Возвращает «гвард-интервал» в секундах для симметричного окна и ровной ошибки."""
        s = self.sats[sat]
        dt = s.dt_nominal
        if not math.isfinite(dt):
            raise ValueError(f"Not enough epochs for satellite {sat}.")
        return ((order + 1) // 2) * dt  # половина окна в шагах

    def state(self, sat: str, t_utc: datetime, order: int = 9) -> Dict[str, np.ndarray | float]:
        """Интерполирует состояние спутника (r, v, clk, clk_rate) в заданный момент UTC."""
        if t_utc.tzinfo is None:
            raise ValueError("t_utc must be timezone-aware in UTC.")
        t = _to_seconds_of_day(t_utc)

        series = self.sats.get(sat)
        if series is None:
            raise KeyError(f"Satellite {sat} not found. Available: {sorted(self.sats)[:8]} ...")

        # Контроль безопасной зоны
        g = self.guard_interval(sat, order)
        t_min = float(series.t_s[0]) + g
        t_max = float(series.t_s[-1]) - g
        if not (t_min <= t <= t_max):
            raise ValueError(
                f"t outside guard interval for uniform error. "
                f"Allowed [{t_min:.1f}, {t_max:.1f}] s-of-day; got {t:.1f}. "
                f"Try a lower order or evaluate further from the edges."
            )

        # Узлы окна (order+1) вокруг t
        idx = _select_window(series.t_s, t, order + 1)
        x_nodes = series.t_s[idx]

        # Предвычисляем веса барицентрики
        w = barycentric_weights(x_nodes)

        # Интерполяция координат и их производной
        r = np.empty(3, dtype=float)
        v = np.empty(3, dtype=float)
        for k in range(3):
            y = series.r_m[idx, k]
            r[k] = barycentric_eval(x_nodes, y, w, t)
            v[k] = barycentric_deriv(x_nodes, y, w, t)

        # Интерполяция часов и их производной
        y_clk = series.clk_s[idx]
        clk = float(barycentric_eval(x_nodes, y_clk, w, t))
        clk_rate = float(barycentric_deriv(x_nodes, y_clk, w, t))

        return {"r_m": r, "v_mps": v, "clk_s": clk, "clk_rate_sps": clk_rate}


# Окно узлов

def _select_window(nodes: np.ndarray, x: float, n: int) -> np.ndarray:
    """Возвращает индексы n ближайших узлов к x, подрезая окно у краёв ряда."""
    if n > len(nodes):
        raise ValueError("Not enough nodes to build requested window.")
    i = int(np.searchsorted(nodes, x))       # точка вставки
    left = max(0, i - n // 2)                # центрируем окно
    right = left + n
    if right > len(nodes):
        right = len(nodes)
        left = right - n
    return np.arange(left, right, dtype=int)


# Барицентрический Лагранж

def barycentric_weights(x: np.ndarray) -> np.ndarray:
    """Вычисляет первые барицентрические веса w_i=1/∏_{j≠i}(x_i−x_j) для узлов x."""
    x = np.asarray(x, dtype=float)
    n = x.size
    w = np.ones(n, dtype=float)
    for i in range(n):
        prod = 1.0
        xi = x[i]
        for j in range(n):
            if i == j:
                continue
            prod *= (xi - x[j])
        if prod == 0.0:
            raise ZeroDivisionError("Duplicate nodes in window.")
        w[i] = 1.0 / prod
    return w


def barycentric_eval(x: np.ndarray, y: np.ndarray, w: np.ndarray, t: float) -> float:
    """Возвращает значение интерполянта Лагранжа в точке t (совпадение с узлом даёт y узла)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    diff = t - x
    mask_zero = np.isclose(diff, 0.0, atol=0.0)
    if np.any(mask_zero):
        return float(y[mask_zero.argmax()])

    u = w / diff             # u_i = w_i / (t - x_i)
    S0 = float(np.dot(u, y)) # sum u_i y_i
    S1 = float(np.sum(u))    # sum u_i
    return S0 / S1


def barycentric_deriv(x: np.ndarray, y: np.ndarray, w: np.ndarray, t: float) -> float:
    """Возвращает первую производную интерполянта Лагранжа в точке t (устойчивая формула)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    diff = t - x
    mask_zero = np.isclose(diff, 0.0, atol=0.0)
    if np.any(mask_zero):
        k = int(np.argmax(mask_zero))
        # Формула предельного значения производной в узле.
        s = 0.0
        for j in range(x.size):
            if j == k:
                continue
            s += (w[j] / w[k]) * (y[k] - y[j]) / (x[k] - x[j])
        return float(s)

    u = w / diff                         # u_i
    S0 = float(np.dot(u, y))             # sum u_i y_i
    S1 = float(np.sum(u))                # sum u_i

    um = w / (diff * diff)               # w_i / (t - x_i)^2
    C = float(np.dot(um, y))             # sum w_i y_i / (t - x_i)^2
    D = float(np.sum(um))                # sum w_i / (t - x_i)^2

    # Производная p'(t) = (-C*S1 + S0*D) / S1^2.
    return float((-C * S1 + S0 * D) / (S1 * S1))