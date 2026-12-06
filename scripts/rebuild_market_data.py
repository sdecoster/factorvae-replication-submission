"""Build the FactorVAE data handoff from the two pinned Qlib archives."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path
import re
import tarfile
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


HISTORY = 20
SEED = 42
HOLDOUT_SIZES = (50, 100, 200)
SPLITS = {
    "train": ("2010-01-01", "2017-12-31"),
    "validation": ("2018-01-01", "2018-12-31"),
    "test": ("2019-01-01", "2020-12-31"),
}
A_SHARE = re.compile(r"(?:SH(?:60|68)|SZ(?:00|30))\d{4}")
FIELDS = ("open", "high", "low", "close", "volume", "change", "factor")
ARCHIVE_HASHES = {
    "stocks": "f75568b476c2d9e12d6d2326ac38c9894cd6d90944a12b2373a771ffa6c686a4",
    "index": "118cd97629e177b65c3d6986fe16e695a8019f97ba0ca3368e51a6c0fbbd9402",
}


def verify_archive(path, source):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_HASHES[source]:
        raise ValueError(f"Unexpected {source} archive checksum: {digest}")


def read_binary(blob):
    values = np.frombuffer(blob, dtype="<f4")
    return int(values[0]), values[1:]


def align(binary, positions):
    out = np.full(positions.shape, np.nan, dtype=np.float32)
    if binary is not None:
        start, values = binary
        offsets = positions - start
        valid = (offsets >= 0) & (offsets < len(values))
        out[valid] = values[offsets[valid]]
    return out


def stock_fields(archive):
    """Yield consecutive Qlib members grouped by instrument."""
    def matches():
        for member in archive:
            key = re.fullmatch(r"[^/]+/features/([^/]+)/([^/]+)\.day\.bin", member.name)
            if key and A_SHARE.fullmatch(key[1].upper()) and key[2] in FIELDS:
                yield key[1].upper(), key[2], member

    seen = set()
    for ticker, group in groupby(matches(), key=lambda item: item[0]):
        if ticker in seen:
            raise ValueError(f"Archive is not grouped by instrument: {ticker}")
        seen.add(ticker)
        yield ticker, {name: read_binary(archive.extractfile(member).read())
                       for _, name, member in group}


def as_arrow(columns):
    return pa.table({
        name: pa.array(values, from_pandas=True)
        for name, values in columns.items()
    })


def record_batch(buffers, name, columns):
    buffers[name].append(as_arrow(columns))


def flush(buffers, writers, stack, output):
    for name, queue in buffers.items():
        if queue:
            batch = pa.concat_tables(queue).combine_chunks()
            if name not in writers:
                writers[name] = stack.enter_context(pq.ParquetWriter(
                    output / f"{name}.parquet", batch.schema, compression="zstd"
                ))
            writers[name].write_table(batch)
            queue.clear()


def build(stock_path, index_path, output):
    verify_archive(stock_path, "stocks")
    verify_archive(index_path, "index")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.parquet")):
        raise ValueError("Choose an output directory without existing Parquet files.")

    with zipfile.ZipFile(index_path) as index:
        index_dates = np.array(index.read("calendars/day.txt").decode().split(), dtype="datetime64[D]")
        index_members = index.read("instruments/csi300.txt").decode().splitlines()
        index_close = read_binary(index.read("features/sh000300/close.day.bin"))

    with ExitStack() as stack:
        archive = stack.enter_context(tarfile.open(stock_path, "r|gz"))
        for member in archive:
            if member.name == "qlib_bin/calendars/day.txt":
                source_dates = np.array(archive.extractfile(member).read().decode().split(), dtype="datetime64[D]")
                break
        else:
            raise ValueError("Missing community trading calendar")

        first_training = source_dates.searchsorted(np.datetime64(SPLITS["train"][0]))
        last_test = source_dates.searchsorted(np.datetime64(SPLITS["test"][1]), side="right") - 1
        first_source = first_training - 100
        source_positions = np.arange(first_source, last_test + 3)
        dates = source_dates[source_positions]
        sessions = np.arange(len(dates), dtype=np.int32)
        if not np.all(dates[1:] > dates[:-1]):
            raise ValueError("Calendar must be strictly increasing.")
        benchmark_positions = index_dates.searchsorted(dates)
        if not np.array_equal(index_dates[benchmark_positions], dates):
            raise ValueError("Stock and benchmark calendars disagree in the export window.")

        members_by_ticker = {}
        for line in index_members:
            ticker, start, end = line.split()
            dates_in_index = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
            if dates_in_index.any():
                member_mask = members_by_ticker.setdefault(ticker, np.zeros(len(dates), dtype=bool))
                member_mask |= dates_in_index

        split_masks = {}
        for split, (start, end) in SPLITS.items():
            in_split = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
            if split != "test":
                # Labels on the final two sessions would cross into the next split.
                in_split[np.flatnonzero(in_split)[-2:]] = False
            split_masks[split] = in_split

        buffers = {k: [] for k in ("bars", *SPLITS)}
        writers = {}
        summaries = {split: Counter() for split in SPLITS}
        daily = {split: np.zeros(len(dates), dtype=np.int32) for split in SPLITS}
        candidates = []
        valid_quotes = {}
        ended_in_sample = []
        bar_symbols = 0

        for ticker, blobs in stock_fields(archive):
            raw = {key: align(blobs.get(key), source_positions) for key in FIELDS}
            tradable = np.logical_and.reduce([
                np.isfinite(raw[key]) & (raw[key] > 0) for key in FIELDS[:5]
            ])
            # Treat crossed OHLC values as missing. Allow small binary rounding error.
            o, h, l, c = (raw[key] for key in FIELDS[:4])
            tradable &= (h >= np.maximum.reduce([o, l, c]) * (1 - 1e-6))
            tradable &= (l <= np.minimum.reduce([o, h, c]) * (1 + 1e-6))
            if ticker in members_by_ticker:
                valid_quotes[ticker] = tradable
            bar_ids = sessions[tradable]
            if not len(bar_ids):
                continue
            bar_symbols += 1

            close_start, closes = blobs["close"]
            last_close = np.flatnonzero(np.isfinite(closes) & (closes > 0))[-1] + close_start
            if first_training <= last_close <= last_test:
                ended_in_sample.append(ticker)

            record_batch(buffers, "bars", {
                "instrument": np.repeat(ticker, len(bar_ids)),
                "session_id": bar_ids, "date": dates[bar_ids],
                **{key: np.where(np.isfinite(value[bar_ids]), value[bar_ids], np.nan)
                   for key, value in raw.items()},
            })

            history = np.zeros(len(dates), dtype=bool)
            history[HISTORY - 1:] = np.lib.stride_tricks.sliding_window_view(tradable, HISTORY).all(axis=1)
            target = np.full(len(dates), np.nan, dtype=np.float32)
            target_available = tradable[1:-1] & tradable[2:]
            np.divide(c[2:], c[1:-1], out=target[:-2], where=target_available)
            target[:-2] -= 1
            is_member = members_by_ticker.get(ticker, np.zeros(len(dates), dtype=bool))

            for split, in_split in split_masks.items():
                ids = sessions[history & in_split]
                if not len(ids):
                    continue
                valid_target_count = int(np.isfinite(target[ids]).sum())
                summaries[split].update({
                    "instruments": 1, "windows": len(ids),
                    "labeled_windows": valid_target_count,
                    "csi300_windows": int(is_member[ids].sum()),
                })
                daily[split][ids] += 1
                if split == "train" and valid_target_count >= HISTORY:
                    candidates.append(ticker)
                record_batch(buffers, split, {
                    "instrument": np.repeat(ticker, len(ids)),
                    "session_id": ids, "date": dates[ids],
                    "window_start_id": ids - (HISTORY - 1),
                    "label_start_date": dates[ids + 1],
                    "label_end_date": dates[ids + 2],
                    "forward_return": target[ids],
                    "in_csi300": is_member[ids],
                })

            if len(buffers["bars"]) >= 64:
                flush(buffers, writers, stack, output)
        flush(buffers, writers, stack, output)

    # Select nested cohorts using only dates and label coverage within training.
    held_out = np.random.default_rng(SEED).permutation(sorted(candidates))[:max(HOLDOUT_SIZES)]
    ranks = np.arange(1, len(held_out) + 1, dtype=np.int16)
    pq.write_table(as_arrow({
        "instrument": held_out, "rank": ranks,
    }), output / "holdouts.parquet", compression="zstd")

    csi_batches = []
    for ticker, mask in sorted(members_by_ticker.items()):
        ids = sessions[mask]
        quote_mask = valid_quotes.get(ticker, np.zeros(len(dates), dtype=bool))
        csi_batches.append(as_arrow({
            "instrument": np.repeat(ticker, len(ids)),
            "session_id": ids, "date": dates[ids],
            "bar_available": quote_mask[ids],
        }))
    pq.write_table(pa.concat_tables(csi_batches), output / "csi300.parquet", compression="zstd")
    benchmark_close = align(index_close, benchmark_positions)
    if not np.isfinite(benchmark_close).all():
        raise ValueError("Incomplete CSI 300 benchmark quotes.")
    pq.write_table(as_arrow({
        "session_id": sessions, "date": dates, "close": benchmark_close,
    }), output / "sessions.parquet", compression="zstd")

    report = {
        "stock_archive_sha256": ARCHIVE_HASHES["stocks"],
        "index_archive_sha256": ARCHIVE_HASHES["index"],
        "bar_instruments": bar_symbols,
        "archive_close_histories_ending_in_2010_2020": len(ended_in_sample),
        "holdout_seed": SEED, "holdout_candidate_count": len(candidates),
        "holdout_cohort_sizes": HOLDOUT_SIZES,
        "splits": {
            split: {**summary, "sessions": int(split_masks[split].sum()),
                    "median_daily_windows": float(np.median(daily[split][split_masks[split]]))}
            for split, summary in summaries.items()
        },
    }
    (output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.stocks, args.index, args.output)
