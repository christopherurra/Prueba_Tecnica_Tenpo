import pandas as pd


def read_fred_series(series_id: str) -> pd.DataFrame:
    """
    Lee una serie desde FRED usando fredgraph.csv (sin API key).
    Soporta formatos:
      - DATE + <SERIES_ID>
      - observation_date + value (si alguna vez cambias el endpoint)
    Retorna df con columnas: date, value (float), ordenado y sin NaN.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url)

    cols = [c.strip() for c in df.columns]
    df.columns = cols

    # Caso 1: formato típico fredgraph.csv => DATE y <series_id>
    if "DATE" in df.columns and series_id in df.columns:
        out = df.rename(columns={"DATE": "date", series_id: "value"}).copy()

    # Caso 2: algunas variantes => date y value ya vienen listos
    elif "date" in df.columns and "value" in df.columns:
        out = df[["date", "value"]].copy()

    # Caso 3: formato tipo observations => observation_date y value
    elif "observation_date" in df.columns and ("value" in df.columns or series_id in df.columns):
        value_col = "value" if "value" in df.columns else series_id
        out = df.rename(columns={"observation_date": "date", value_col: "value"}).copy()

    else:
        raise ValueError(
            f"Formato inesperado. Columnas recibidas: {df.columns.tolist()} "
            f"(series_id={series_id})."
        )

    out["date"] = pd.to_datetime(out["date"])
    out["value"] = pd.to_numeric(out["value"], errors="coerce")  # '.' -> NaN
    out = out.dropna().sort_values("date").reset_index(drop=True)
    return out