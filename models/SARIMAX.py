import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

def make_step(index, t0):
    return (index >= t0).astype(int)

def make_pulse(index, t0):
    return (index == t0).astype(int)

def make_decay(index, t0, lam = 0.9):
    x = np.zeros(len(index), dtype=float)
    mask = index >= t0
    x[mask] = lam ** np.arange(np.sum(mask))
    return x

def fit_sarimax(y, exog = None, order=(1,1,1)):
    m = SARIMAX(y,exog=exog, order=order, trend='c', enforce_stationarity=False, enforce_invertibility=False)
    return m.fit(disp=False)

def sensitivity_run(df, col, t0, pre_start, pre_end, post_start, post_end, k_exclusion_days=0, spec="permanent"):
    # Definir ventana + exclusión
    idx = df.index
    exclude_start = pd.to_datetime(t0) - pd.Timedelta(days=k_exclusion_days)
    exclude_end = pd.to_datetime(t0) + pd.Timedelta(days=k_exclusion_days)

    # Construir conjuntos de entrenamiento
    pre_mask = (idx >= pre_start) & (idx <= pre_end)
    post_mask = (idx >= post_start) & (idx <= post_end)

    # Máscara de entrenamiento excluyendo ventana alrededor del evento
    train_mask = pre_mask & ~( (idx >= exclude_start) & (idx <= exclude_end) )

    # Datos de entrenamiento
    y_train = df.loc[train_mask, col].dropna()

    # Construir variables exógenas según especificación
    if spec == "permanent":
        exog_full = make_step(df.index, pd.to_datetime(t0))
    elif spec == "transitory_pulse":
        exog_full = make_pulse(df.index, pd.to_datetime(t0))
    elif spec == "transitory_decay":
        exog_full = make_decay(df.index, pd.to_datetime(t0), lam=0.9)
    elif spec == "mixed":
        exog_full = np.c_[make_step(df.index, pd.to_datetime(t0)), make_decay(df.index, pd.to_datetime(t0), lam=0.9)]
    else:
        raise ValueError("spec must be one of 'permanent', 'transitory_pulse', 'transitory_decay', or 'mixed'")
    
    # Subconjunto de exógenas para entrenamiento
    exog_train = None if exog_full is None else exog_full[train_mask]

    # Fit SARIMAX model
    res = fit_sarimax(y_train, exog=exog_train, order=(1,1,1))

    # forecast contrafactual para periodo post-evento
    post_idx = df.loc[post_mask].index
    if exog_full is None:
        exog_cf = None
    else:
        exog_cf = np.zeros((len(post_idx), exog_full.shape[1])) if exog_full.ndim == 2 else np.zeros(len(post_idx))

    fc = res.get_forecast(steps=len(post_idx), exog=exog_cf)
    y_cf = pd.Series(fc.predicted_mean, index=post_idx)

    # Datos observados en periodo post-evento
    y_obs = df.loc[post_idx, col]
    eff = y_obs - y_cf

    # Resultados
    return {"spec": spec, # especificación del modelo
             "k_exclude_days": k_exclusion_days, # días excluidos alrededor del evento
             "effect_mean": float(np.nanmean(eff)), # efecto promedio estimado
             "effect_median": float(np.nanmedian(eff)), # efecto mediano estimado
             "aic": float(res.aic) # AIC del modelo ajustado
             }