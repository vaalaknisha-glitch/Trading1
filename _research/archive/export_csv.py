# Converts C:\Trading\_research\data\*.parquet -> C:\Trading\_research\csv\*.csv.gz (read-only for source files)
from pathlib import Path
import gzip
import polars as pl

src = Path(r"C:\Trading\_research\data")
dst = Path(r"C:\Trading\_research\csv")
dst.mkdir(exist_ok=True)
files = sorted(src.glob("*.parquet"))
for i, f in enumerate(files, 1):
    out = dst / (f.stem + ".csv.gz")
    df = pl.read_parquet(f)
    with gzip.open(out, "wb") as g:
        df.write_csv(g)
    print(f"{i}/{len(files)} {out.name}")
print("DONE")
