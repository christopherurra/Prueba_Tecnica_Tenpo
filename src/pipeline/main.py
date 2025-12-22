from src.pipeline.config import PipelineConfig
from src.pipeline.run import run_pipeline


if __name__ == "__main__":
    cfg = PipelineConfig(
        series_id="DEXUSUK",
        t0="2016-06-24",
        arima_order=(1, 1, 1),
        output_dir="outputs",
        save_plots=True,
    )

    summary = run_pipeline(cfg)

    print("=== Pipeline summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
