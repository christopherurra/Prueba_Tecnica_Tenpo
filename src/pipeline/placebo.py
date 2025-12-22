import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sample_placebo_dates(
    pre_df: pd.DataFrame,
    n_placebos: int = 50,
    min_pre_window_days: int = 365,
    min_post_window_days: int = 90,
    seed: int = 42,
    t0_real: str = None,
) -> pd.DatetimeIndex:
    """
    Selecciona fechas placebo dentro del pre.

    Reglas:
    - Debe haber al menos min_pre_window_days de historia antes de la fecha placebo
    - Debe haber al menos min_post_window_days después de la fecha placebo (aún dentro del pre)
    - Si t0_real se entrega, se asegura que los placebos queden estrictamente antes del evento real

    pre_df: DataFrame con columnas ['date','value'] del período pre (ordenable por date).
    """
    rng = np.random.default_rng(seed)
    df = pre_df.sort_values("date").reset_index(drop=True).copy()

    if "date" not in df.columns:
        raise ValueError("pre_df debe contener columna 'date'.")

    min_date = df["date"].min()
    max_date = df["date"].max()

    # reforzar límite superior si se entrega t0_real
    if t0_real is not None:
        t0_real_dt = pd.to_datetime(t0_real)
        max_date = min(max_date, t0_real_dt - pd.Timedelta(days=1))

    start_allowed = min_date + pd.Timedelta(days=min_pre_window_days)
    end_allowed = max_date - pd.Timedelta(days=min_post_window_days)

    candidates = df[(df["date"] >= start_allowed) & (df["date"] <= end_allowed)]["date"]

    if len(candidates) == 0:
        raise ValueError(
            "No hay fechas candidatas para placebo con esas restricciones. "
            "Reduce min_pre_window_days/min_post_window_days o revisa el rango."
        )

    k = min(n_placebos, len(candidates))
    chosen = rng.choice(candidates.to_numpy(), size=k, replace=False)
    chosen = pd.to_datetime(chosen)
    chosen = pd.DatetimeIndex(chosen).sort_values()
    return chosen


def placebo_effects_arima_its(
    full_df: pd.DataFrame,
    placebo_dates,
    fit_func,
    forecast_func,
    order=(1, 1, 1),
    post_horizon_days: int = 90,
) -> pd.DataFrame:
    """
    Para cada fecha placebo T0:
    - entrena ARIMA en datos < T0
    - construye contrafactual para la ventana [T0, T0 + post_horizon_days]
    - estima efecto placebo como promedio(observado - contrafactual) en esa ventana

    full_df debe tener columnas ['date','value'] y estar ordenado.
    """
    df = full_df.sort_values("date").reset_index(drop=True).copy()
    df = df.dropna()

    if "date" not in df.columns or "value" not in df.columns:
        raise ValueError("full_df debe contener columnas ['date','value'].")

    results = []
    for t0 in placebo_dates:
        t0 = pd.to_datetime(t0)

        pre = df[df["date"] < t0].copy()
        post_end = t0 + pd.Timedelta(days=post_horizon_days)
        post = df[(df["date"] >= t0) & (df["date"] <= post_end)].copy()

        # requisitos mínimos para estabilidad
        if pre.shape[0] < 50 or post.shape[0] < 10:
            continue

        y_pre = pre.set_index("date")["value"]
        res = fit_func(y_pre, order=order)

        y_cf = forecast_func(res, steps=len(post))
        y_cf = np.asarray(y_cf, dtype=float)

        eff = post["value"].to_numpy(dtype=float) - y_cf

        results.append(
            {
                "placebo_date": t0,
                "effect_mean": float(np.nanmean(eff)),
                "n_obs": int(len(eff)),
            }
        )

    return pd.DataFrame(results).sort_values("placebo_date").reset_index(drop=True)


def placebo_p_value(placebo_df: pd.DataFrame, real_effect: float) -> float:
    """
    p-valor empírico (2 colas): proporción de placebos con |efecto| >= |real_effect|.
    """
    if placebo_df is None or placebo_df.empty:
        return float("nan")

    vals = placebo_df["effect_mean"].to_numpy(dtype=float)
    return float(np.mean(np.abs(vals) >= np.abs(real_effect)))


def plot_placebo_distribution(
    placebo_df: pd.DataFrame,
    real_effect: float,
    title: str,
    output_path: str = None,
    show: bool = False,
) -> None:
    """
    Histograma de efectos placebo + línea del efecto real.
    """
    if placebo_df is None or placebo_df.empty:
        return

    vals = placebo_df["effect_mean"].to_numpy(dtype=float)

    plt.figure()
    plt.hist(vals, bins=20)
    plt.axvline(real_effect, linestyle="--", label="Efecto real")
    plt.title(title)
    plt.xlabel("Efecto promedio (placebo)")
    plt.ylabel("Frecuencia")
    plt.legend()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    elif show:
        plt.show()
    else:
        plt.close()