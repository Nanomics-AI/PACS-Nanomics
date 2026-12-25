"""Read PACS internal indexed CSVs without interpreting literal IDs as NA."""
import csv
from pathlib import Path
import pandas as pd

def read_indexed(path):
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as f:
        header=next(csv.reader(f))
    # Internal files have a single index column, sometimes unnamed.
    key=header[0] or 'Unnamed: 0'
    if len(set(header))!=len(header): raise ValueError(f'Duplicate CSV headers: {path}')
    text={'material_id','plate','donor_id','role','biological_group','module'} if path.stem in {'metadata','modules','source-groups','target-groups','validation-groups'} else set()
    df=pd.read_csv(path,encoding='utf-8-sig',dtype={k:str for k in {key}|text},keep_default_na=False,na_values={k:[''] for k in header[1:]})
    df=df.set_index(key);df.index.name=header[0] or None
    if not df.index.is_unique or any(not str(v).strip() for v in df.index): raise ValueError(f'Invalid CSV row IDs: {path}')
    return df
