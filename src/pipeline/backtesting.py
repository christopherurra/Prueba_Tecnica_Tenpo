import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def rolling_forecast_arima(
    pre_df: pd.DataFrame,
    fit_func,
    order=(1, 1, 1),
    start_train_size: int = 252,
    horizon: int = 1,
    step: int = 1,
) -> pd.DataFrame:
    """
    Rolling/expanding window backtest en el período pre.

    pre_df: DataFrame con columnas ['date','value'] ordenado por fecha.
    fit_func: función de entrenamiento ARIMA. Firma esperada:
              fit_func(y_pre: pd.Series, order=...) -> res (statsmodels)
    order: (p,d,q)
    start_train_size: tamaño inicial del set de entrenamiento
    horizon: pasos a pronosticar (1 recomendado)
    step: cada cuántas observaciones avanzar en el rolling

    Retorna DataFrame con columnas: date, y_true, y_pred, error
    """
    df = pre_df.sort_values("date").reset_index(drop=True).copy()

    if "date" not in df.columns or "value" not in df.columns:
        raise ValueError("pre_df debe contener columnas: ['date','value'].")

    if len(df) <= start_train_size + horizon:
        raise ValueError("pre_df demasiado corto para backtesting con esos parámetros.")

    preds, trues, dts = [], [], []

    for train_end in range(start_train_size, len(df) - horizon + 1, step):
        train_slice = df.iloc[:train_end].copy()
        test_slice = df.iloc[train_end:train_end + horizon].copy()

        y_train = train_slice.set_index("date")["value"]

        res = fit_func(y_train, order=order)
        fc = res.get_forecast(steps=horizon).predicted_mean

        y_pred = float(fc.iloc[-1])
        y_true = float(test_slice["value"].iloc[-1])
        dt = test_slice["date"].iloc[-1]

        preds.append(y_pred)
        trues.append(y_true)
        dts.append(dt)

    bt_df = pd.DataFrame({"date": dts, "y_true": trues, "y_pred": preds})
    bt_df["error"] = bt_df["y_true"] - bt_df["y_pred"]
    return bt_df


def compute_bt_metrics(bt_df: pd.DataFrame) -> dict:
    err = bt_df["error"].to_numpy(dtype=float)
    mae = float(np.nanmean(np.abs(err)))
    rmse = float(np.sqrt(np.nanmean(err ** 2)))
    return {"mae": mae, "rmse": rmse, "n_forecasts": int(bt_df.shape[0])}


def plot_backtest(bt_df: pd.DataFrame, title: str, output_path: str = None, show: bool = False) -> None:
    plt.figure()
    plt.plot(bt_df["date"], bt_df["y_true"], label="Real (pre)")
    plt.plot(bt_df["date"], bt_df["y_pred"], label="Pronóstico (rolling 1-step)")
    plt.title(title)
    plt.xlabel("Fecha")
    plt.ylabel("Valor")
    plt.legend()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    elif show:
        plt.show()
    else:
        plt.close()