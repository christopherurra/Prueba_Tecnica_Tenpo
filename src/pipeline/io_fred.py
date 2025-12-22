import pandas as pd

def read_fred_series(series_id: str) -> pd.DataFrame:
    """
    Lee una serie desde FRED (fredgraph.csv).
    Retorna df con columnas: date (datetime), value (float), ordenado y sin NaN.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    #url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={dataset}&cosd={str(start_date)[:10]}&coed={str(end_date)[:10]}'
    df = pd.read_csv(url)

    # FRED: DATE + <SERIES_ID>
    if df.shape[1] != 2:
        raise ValueError(f"Formato inesperado de FRED CSV: columnas={df.columns.tolist()}")

    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["observation_date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # '.' -> NaN
    df = df.dropna().sort_values("date").reset_index(drop=True)
    return df