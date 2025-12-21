import pandas as pd 

def read_fred_data(dataset, start_date, end_date): 
    # La función utiliza fechas en formato YYYY-MM-DD para cosd y coed 
    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={dataset}&cosd={str(start_date)[:10]}&coed={str(end_date)[:10]}' 
    return pd.read_csv(url, index_col= 'observation_date', parse_dates=True, na_values='.') 

def base_DEXUSUK():
    PRE_PERIOD = ('2007-01-01', '2019-12-31')
    POST_PERIOD = ('2020-01-01', '2025-12-31')
    return read_fred_data('DEXUSUK', PRE_PERIOD[0], POST_PERIOD[1])