import numpy as np
import pandas as pd


def compute_effect(post: pd.DataFrame, y_cf_post: pd.Series) -> pd.DataFrame:
    """
    Devuelve un DataFrame con:
      date, observed, counterfactual, effect
    """
    if len(post) != len(y_cf_post):
        raise ValueError("post y y_cf_post tienen distinto largo.")

    out = pd.DataFrame({
        "date": post["date"].values,
        "observed": post["value"].values,
        "counterfactual": np.asarray(y_cf_post),
    })
    out["effect"] = out["observed"] - out["counterfactual"]
    return out


def summarize_effect(effect_df: pd.DataFrame) -> dict:
    eff = effect_df["effect"].to_numpy()
    return {
        "effect_mean": float(np.nanmean(eff)),
        "effect_median": float(np.nanmedian(eff)),
        "observed_mean": float(np.nanmean(effect_df["observed"].to_numpy())),
        "counterfactual_mean": float(np.nanmean(effect_df["counterfactual"].to_numpy())),
    }