from src.pipeline.config import PipelineConfig
from src.pipeline.io_fred import read_fred_series
from src.pipeline.split import split_pre_post
from src.pipeline.modeling_arima import fit_arima, forecast_counterfactual
from src.pipeline.evaluation import compute_effect, summarize_effect
from src.pipeline.plots import (
    plot_series,
    plot_observed_vs_counterfactual,
    plot_effect,
    make_plot_paths,
)


def run_pipeline(cfg: PipelineConfig) -> dict:
    # 1) Read
    df = read_fred_series(cfg.series_id)

    # 2) Split
    pre, post, t0_dt = split_pre_post(df, cfg.t0)

    # 3) Fit ARIMA on pre
    y_pre = pre.set_index("date")["value"]
    res = fit_arima(y_pre, order=cfg.arima_order)

    # 4) Forecast counterfactual for post horizon
    y_cf_post = forecast_counterfactual(res, steps=len(post))

    # 5) Effect + summary
    effect_df = compute_effect(post, y_cf_post)
    summary = summarize_effect(effect_df)

    # 6) Plots
    if cfg.save_plots:
        paths = make_plot_paths(cfg.output_dir)
        plot_series(df, t0_dt, title=f"{cfg.series_id} | Serie completa", output_path=paths["series"])
        plot_observed_vs_counterfactual(effect_df, t0_dt, title=f"{cfg.series_id} | Observado vs Contrafactual", output_path=paths["counterfactual"])
        plot_effect(effect_df, t0_dt, title=f"{cfg.series_id} | Efecto estimado", output_path=paths["effect"])
        summary["plot_paths"] = paths

    # Métricas modelo (útil para el test)
    summary["aic"] = float(res.aic)
    summary["arima_order"] = cfg.arima_order
    summary["series_id"] = cfg.series_id
    summary["t0"] = cfg.t0

    return summary