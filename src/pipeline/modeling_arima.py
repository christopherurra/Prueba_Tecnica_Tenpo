import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def fit_arima(y_pre: pd.Series, order=(1, 1, 1)):
    """
    Ajusta ARIMA(p,d,q) usando SARIMAX como motor.
    y_pre debe venir indexada por fecha (DatetimeIndex).
    """
    model = SARIMAX(
        y_pre,
        order=order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    return res


def forecast_counterfactual(res, steps: int) -> pd.Series:
    """
    Pronóstico del contrafactual para 'steps' períodos hacia adelante.
    """
    fc = res.get_forecast(steps=steps)
    return fc.predicted_mean