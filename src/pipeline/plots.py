import os
import matplotlib.pyplot as plt
from typing import Optional


def _save_or_show(path: Optional[str], show: bool):
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
    elif show:
        plt.show()
    else:
        plt.close()


def plot_series(df, t0_dt, title: str, output_path: Optional[str] = None, show: bool = False):
    plt.figure()
    plt.plot(df["date"], df["value"])
    plt.axvline(t0_dt, linestyle="--")
    plt.title(title)
    plt.xlabel("Fecha")
    plt.ylabel("Valor")
    _save_or_show(output_path, show)


def plot_observed_vs_counterfactual(effect_df, t0_dt, title: str, output_path: Optional[str] = None, show: bool = False):
    plt.figure()
    plt.plot(effect_df["date"], effect_df["observed"], label="Observado")
    plt.plot(effect_df["date"], effect_df["counterfactual"], label="Contrafactual (ARIMA pre)")
    plt.axvline(t0_dt, linestyle="--")
    plt.title(title)
    plt.xlabel("Fecha")
    plt.ylabel("Valor")
    plt.legend()
    _save_or_show(output_path, show)


def plot_effect(effect_df, t0_dt, title: str, output_path: Optional[str] = None, show: bool = False):
    plt.figure()
    plt.plot(effect_df["date"], effect_df["effect"], label="Efecto = Observado - Contrafactual")
    plt.axhline(0, linestyle="--")
    plt.axvline(t0_dt, linestyle="--")
    plt.title(title)
    plt.xlabel("Fecha")
    plt.ylabel("Efecto")
    plt.legend()
    _save_or_show(output_path, show)


def make_plot_paths(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    return {
        "series": os.path.join(output_dir, "01_serie_completa.png"),
        "counterfactual": os.path.join(output_dir, "02_observado_vs_contrafactual.png"),
        "effect": os.path.join(output_dir, "03_efecto_estimado.png"),
    }