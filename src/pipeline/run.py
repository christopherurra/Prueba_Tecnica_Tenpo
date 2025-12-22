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
from src.pipeline.backtesting import rolling_forecast_arima, compute_bt_metrics, plot_backtest
from src.pipeline.placebo import (
    sample_placebo_dates,
    placebo_effects_arima_its,
    plot_placebo_distribution,
    placebo_p_value,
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
    
    # ---------- Backtesting (pre) ----------
    # rolling 1-step para validar capacidad predictiva en pre
    bt_df = rolling_forecast_arima(
        pre_df=pre[["date", "value"]],
        fit_func=fit_arima,
        order=cfg.arima_order,
        start_train_size=252,  # ~1 año hábil
        horizon=1,
        step=5,  # cada 5 días para acelerar
    )
    bt_metrics = compute_bt_metrics(bt_df)
    summary["backtest"] = bt_metrics

    if cfg.save_plots:
        # Reutiliza output_dir del config
        bt_plot_path = f"{cfg.output_dir}/04_backtest_pre.png"
        plot_backtest(bt_df, title=f"{cfg.series_id} | Backtest pre (rolling 1-step)", output_path=bt_plot_path)
        summary["backtest_plot"] = bt_plot_path

    # ---------- Placebo tests (temporal) ----------
    # Placebos dentro del pre (falsificación)
    placebo_dates = sample_placebo_dates(
        pre_df=pre[["date", "value"]],
        n_placebos=50,
        min_pre_window_days=365,
        min_post_window_days=90,
        seed=42,
    )

    placebo_df = placebo_effects_arima_its(
        full_df=df[["date", "value"]],
        placebo_dates=placebo_dates,
        fit_func=fit_arima,
        forecast_func=forecast_counterfactual,
        order=cfg.arima_order,
        post_horizon_days=90,
    )

    # efecto real: promedio del effect_df (post real)
    real_effect = float(effect_df["effect"].mean())
    summary["real_effect_mean"] = real_effect

    pv = placebo_p_value(placebo_df, real_effect)
    summary["placebo_p_value_empirical"] = pv
    summary["n_placebos_used"] = int(placebo_df.shape[0])

    if cfg.save_plots:
        placebo_plot_path = f"{cfg.output_dir}/05_placebo_distribution.png"
        plot_placebo_distribution(
            placebo_df,
            real_effect=real_effect,
            title=f"{cfg.series_id} | Placebo distribution vs real effect",
            output_path=placebo_plot_path,
        )
        summary["placebo_plot"] = placebo_plot_path   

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