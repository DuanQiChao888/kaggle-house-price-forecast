"""Build a price-free location lookup using a strict list of Parquet columns."""

import argparse
import hashlib
import io
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd

PIN = "451b9a1cf0f490c3a5980e8470fa8f5c43ebdc72"
URL = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{PIN}/parquet/modeldata/ames.parquet"
SIZE, FOOTER_BYTES = 208826, 11633
COLUMNS = {
    "Lot_Area": "LotArea",
    "Year_Built": "YearBuilt",
    "Year_Remod_Add": "YearRemodAdd",
    "First_Flr_SF": "1stFlrSF",
    "Second_Flr_SF": "2ndFlrSF",
    "Gr_Liv_Area": "GrLivArea",
    "Total_Bsmt_SF": "TotalBsmtSF",
    "Garage_Area": "GarageArea",
    "Wood_Deck_SF": "WoodDeckSF",
    "Open_Porch_SF": "OpenPorchSF",
    "Longitude": "Longitude",
    "Latitude": "Latitude",
}
KEYS = list(COLUMNS.values())[:-2]
CACHE = Path(".cache/locations.csv")
SPARSE_SHA256 = "bd639d31d7e45beef1e59018cf233936c90750c826b8ca2f94963201c4c04d40"
CSV_SHA256 = "dc89ee45edbea743b1f2a02a091cce819a604147abc16d29b165bac9c1bbb824"


def download():
    import pyarrow.parquet as pq
    import requests

    # Build an in-memory sparse Parquet file. Fetch only metadata and
    # individually approved feature chunks, never a full dataset.
    buf = bytearray(SIZE)
    buf[:4] = b"PAR1"
    selected = []
    with requests.Session() as sess:

        def fetch(a, b):
            for attempt in range(4):
                try:
                    headers = {"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"}
                    with sess.get(URL, headers=headers, stream=True, timeout=(7, 25)) as r:
                        r.raise_for_status()
                        if (
                            r.status_code != 206
                            or r.headers.get("Content-Range") != f"bytes {a}-{b}/{SIZE}"
                        ):
                            raise ValueError("Server did not honor the exact range request")
                        data = r.content
                        if len(data) != b + 1 - a:
                            raise ValueError("Incomplete column")
                        buf[a : b + 1] = data
                        selected.append((a, b))
                    return
                except requests.RequestException:
                    if attempt == 3:
                        raise
                    time.sleep(attempt + 1)

        footer = SIZE - 8 - FOOTER_BYTES
        fetch(footer, SIZE - 1)
        if struct.unpack("<I", buf[-8:-4])[0] != FOOTER_BYTES:
            raise ValueError("Unexpected Parquet footer size")
        meta = pq.read_metadata(io.BytesIO(buf))
        if meta.num_row_groups != 1 or meta.num_rows != 2930:
            raise ValueError("Unexpected data layout")
        rg = meta.row_group(0)

        def span(name):
            col = rg.column(meta.schema.names.index(name))
            start = col.dictionary_page_offset or col.data_page_offset
            return start, start + col.total_compressed_size - 1

        excluded = [span(name) for name in meta.schema.names if name not in COLUMNS]
        for name in COLUMNS:
            a, b = span(name)
            if not (4 <= a <= b < footer) or any(a <= y and x <= b for x, y in excluded):
                raise ValueError("Column overlaps a disallowed range")
            fetch(a, b)
    print(
        "Downloaded",
        len(selected),
        "approved ranges,",
        sum(b - a + 1 for a, b in selected),
        "bytes",
    )
    if hashlib.sha256(buf).hexdigest() != SPARSE_SHA256:
        raise ValueError("Unexpected checksum for approved Parquet ranges")
    return (
        pq.ParquetFile(io.BytesIO(buf))
        .read(columns=list(COLUMNS), use_threads=False)
        .to_pandas()
        .rename(columns=COLUMNS)
    )


def locations(frame, lookup):
    # No prices or transaction IDs in the matching key. For tied physical
    # attributes average the candidate coordinates, without picking a price.
    coords = ["Longitude", "Latitude"]
    match = lookup.groupby(KEYS, dropna=False)[coords].mean().reset_index()
    out = (
        frame[KEYS]
        .fillna(0.0)
        .merge(match, how="left", on=KEYS, validate="many_to_one", sort=False)
    )
    missing = out[coords].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{missing} rows without coordinates. Use the hedonic model instead.")
    return out[coords].set_axis(frame.index)


def read_lookup(path=CACHE):
    """Accept only the recorded, price-free location cache produced by this module."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m ames.locations or use --model hedonic."
        )
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError(
            "Location cache checksum mismatch. Rebuild it with python -m ames.locations."
        )
    return pd.read_csv(io.BytesIO(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    data = download()
    if list(data) != list(COLUMNS.values()) or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Unexpected columns or missing locations")
    raw = data.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected CSV checksum. Check the pinned package versions.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(raw)
    print(f"Saved {len(data)} location records in {args.output}")


if __name__ == "__main__":
    main()
