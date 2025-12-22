from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class PipelineConfig:
    series_id: str = "DEXUSUK"
    t0: str = "2016-06-24"  # fecha intervención
    arima_order: Tuple[int, int, int] = (1, 1, 1)

    # Opcional: rutas de salida
    output_dir: str = "."
    save_plots: bool = True