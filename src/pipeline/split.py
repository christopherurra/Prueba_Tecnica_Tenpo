import pandas as pd


def split_pre_post(df, t0: str):
    """
    Convención:
      pre  = fechas < t0
      post = fechas >= t0
    """
    t0_dt = pd.to_datetime(t0)
    pre = df[df["date"] < t0_dt].copy()
    post = df[df["date"] >= t0_dt].copy()

    if pre.empty or post.empty:
        raise ValueError("Split pre/post vacío. Revisa t0 y el rango de fechas de la serie.")

    return pre, post, t0_dt
