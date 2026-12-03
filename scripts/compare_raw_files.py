"""Compare EK80 RAW datagram structure without running the processing pipeline.

Example:
    python scripts/compare_raw_files.py normal.raw slow.raw --json-out raw_comparison.json
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import statistics
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from echopype.convert.utils.ek_raw_io import RawSimradFile, SimradEOF

_RAW3_HEADER_SIZE = 152
_RAW3_COUNT_OFFSET = 148
_RAW0_HEADER_SIZE = 84
_RAW0_COUNT_OFFSET = 80
_FIL1_HEADER_SIZE = 148
_TOP_DATAGRAM_COUNT = 10


def _distribution(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {}

    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p95": ordered[p95_index],
        "max": ordered[-1],
    }


def _raw_ping_info(datagram: bytes) -> tuple[str, int] | None:
    datagram_type = datagram[:4].decode("ascii", errors="replace")
    if datagram_type in {"RAW3", "RAW4"}:
        if len(datagram) < _RAW3_HEADER_SIZE:
            return None
        channel = datagram[12:140].split(b"\x00", 1)[0].decode("latin-1").strip()
        data_type = struct.unpack_from("=h", datagram, 140)[0]
        sample_count = struct.unpack_from("=l", datagram, _RAW3_COUNT_OFFSET)[0]
        return f"{datagram_type}|{channel}|data_type={data_type}", sample_count

    if datagram_type == "RAW0":
        if len(datagram) < _RAW0_HEADER_SIZE:
            return None
        channel = struct.unpack_from("=h", datagram, 12)[0]
        mode = struct.unpack_from("=h", datagram, 14)[0]
        sample_count = struct.unpack_from("=l", datagram, _RAW0_COUNT_OFFSET)[0]
        return f"RAW0|channel={channel}|mode={mode}", sample_count

    return None


def _filter_info(
    datagram: bytes,
) -> tuple[str, tuple[int, int], int, int, str] | None:
    if datagram[:4] != b"FIL1" or len(datagram) < _FIL1_HEADER_SIZE:
        return None

    low_date, high_date = struct.unpack_from("=LL", datagram, 4)
    stage = struct.unpack_from("=h", datagram, 12)[0]
    channel = datagram[16:144].split(b"\x00", 1)[0].decode("latin-1").strip()
    coefficient_count = struct.unpack_from("=h", datagram, 144)[0]
    decimation_factor = struct.unpack_from("=h", datagram, 146)[0]
    coefficients = datagram[_FIL1_HEADER_SIZE:]
    signature = hashlib.blake2b(coefficients, digest_size=12).hexdigest()
    stream_name = f"{channel}|stage={stage}"
    return (
        stream_name,
        (low_date, high_date),
        coefficient_count,
        decimation_factor,
        signature,
    )


def scan_file(raw_path: Path) -> dict[str, Any]:
    raw_path = raw_path.expanduser().resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if raw_path.suffix.lower() != ".raw":
        raise ValueError(f"Expected an EK80 .raw file, got: {raw_path}")

    started = time.perf_counter()
    file_size = raw_path.stat().st_size
    sizes_by_type: dict[str, list[int]] = defaultdict(list)
    samples_by_stream: dict[str, list[int]] = defaultdict(list)
    filters_by_stream: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "coefficient_counts": [],
            "decimation_factors": [],
            "timestamps": set(),
            "coefficient_signatures": set(),
            "payload_length_mismatches": 0,
            "datagram_count": 0,
        }
    )
    filter_timestamps: set[tuple[int, int]] = set()
    largest: list[tuple[int, int, dict[str, Any]]] = []
    accounted_bytes = 0
    datagram_count = 0

    with RawSimradFile(raw_path, return_raw=True) as raw_file:
        while True:
            try:
                datagram = raw_file.read(1)
            except SimradEOF:
                break

            datagram_type = datagram[:4].decode("ascii", errors="replace")
            datagram_size = len(datagram) + 8
            accounted_bytes += datagram_size
            datagram_count += 1
            sizes_by_type[datagram_type].append(datagram_size)

            ping_info = _raw_ping_info(datagram)
            stream_name = None
            sample_count = None
            if ping_info is not None:
                stream_name, sample_count = ping_info
                samples_by_stream[stream_name].append(sample_count)

            filter_info = _filter_info(datagram)
            filter_stream = None
            coefficient_count = None
            if filter_info is not None:
                (
                    filter_stream,
                    timestamp,
                    coefficient_count,
                    decimation_factor,
                    signature,
                ) = filter_info
                filter_timestamps.add(timestamp)
                filter_record = filters_by_stream[filter_stream]
                filter_record["datagram_count"] += 1
                filter_record["coefficient_counts"].append(coefficient_count)
                filter_record["decimation_factors"].append(decimation_factor)
                filter_record["timestamps"].add(timestamp)
                filter_record["coefficient_signatures"].add(signature)
                if len(datagram) - _FIL1_HEADER_SIZE != coefficient_count * 8:
                    filter_record["payload_length_mismatches"] += 1

            item = {
                "index": datagram_count,
                "type": datagram_type,
                "size_bytes": datagram_size,
            }
            if stream_name is not None:
                item["stream"] = stream_name
                item["sample_count"] = sample_count
            if filter_stream is not None:
                item["filter_stream"] = filter_stream
                item["coefficient_count"] = coefficient_count

            heapq.heappush(largest, (datagram_size, datagram_count, item))
            if len(largest) > _TOP_DATAGRAM_COUNT:
                heapq.heappop(largest)

    datagram_types = {
        name: {
            "count": len(sizes),
            "bytes_total": sum(sizes),
            "size_bytes": _distribution(sizes),
        }
        for name, sizes in sorted(sizes_by_type.items())
    }
    raw_streams = {
        name: {
            "datagram_count": len(sample_counts),
            "total_samples": sum(sample_counts),
            "samples_per_datagram": _distribution(sample_counts),
        }
        for name, sample_counts in sorted(samples_by_stream.items())
    }
    filter_datagrams = {
        "datagram_count": sum(
            record["datagram_count"] for record in filters_by_stream.values()
        ),
        "unique_timestamps": len(filter_timestamps),
        "by_channel_stage": {
            name: {
                "datagram_count": record["datagram_count"],
                "unique_timestamps": len(record["timestamps"]),
                "coefficient_count": _distribution(record["coefficient_counts"]),
                "decimation_factor": _distribution(record["decimation_factors"]),
                "unique_coefficient_signatures": len(record["coefficient_signatures"]),
                "payload_length_mismatches": record["payload_length_mismatches"],
            }
            for name, record in sorted(filters_by_stream.items())
        },
    }

    return {
        "path": str(raw_path),
        "file_size_bytes": file_size,
        "scan_seconds": time.perf_counter() - started,
        "datagram_count": datagram_count,
        "accounted_bytes": accounted_bytes,
        "unaccounted_bytes": file_size - accounted_bytes,
        "datagram_types": datagram_types,
        "raw_streams": raw_streams,
        "filter_datagrams": filter_datagrams,
        "largest_datagrams": [
            item for _, _, item in sorted(largest, reverse=True)
        ],
    }


def _metric_pair(normal: int | float, slow: int | float) -> dict[str, int | float]:
    return {"normal": normal, "slow": slow, "delta": slow - normal}


def compare_profiles(normal: dict[str, Any], slow: dict[str, Any]) -> dict[str, Any]:
    normal_types = normal["datagram_types"]
    slow_types = slow["datagram_types"]
    type_differences: dict[str, Any] = {}
    for datagram_type in sorted(normal_types.keys() | slow_types.keys()):
        normal_type = normal_types.get(datagram_type, {})
        slow_type = slow_types.get(datagram_type, {})
        type_differences[datagram_type] = {
            "count": _metric_pair(
                normal_type.get("count", 0),
                slow_type.get("count", 0),
            ),
            "bytes_total": _metric_pair(
                normal_type.get("bytes_total", 0),
                slow_type.get("bytes_total", 0),
            ),
            "max_size_bytes": _metric_pair(
                normal_type.get("size_bytes", {}).get("max", 0),
                slow_type.get("size_bytes", {}).get("max", 0),
            ),
        }

    normal_streams = normal["raw_streams"]
    slow_streams = slow["raw_streams"]
    stream_differences: dict[str, Any] = {}
    for stream in sorted(normal_streams.keys() | slow_streams.keys()):
        normal_stream = normal_streams.get(stream, {})
        slow_stream = slow_streams.get(stream, {})
        stream_differences[stream] = {
            "datagram_count": _metric_pair(
                normal_stream.get("datagram_count", 0),
                slow_stream.get("datagram_count", 0),
            ),
            "total_samples": _metric_pair(
                normal_stream.get("total_samples", 0),
                slow_stream.get("total_samples", 0),
            ),
            "max_samples_per_datagram": _metric_pair(
                normal_stream.get("samples_per_datagram", {}).get("max", 0),
                slow_stream.get("samples_per_datagram", {}).get("max", 0),
            ),
        }

    normal_filters = normal["filter_datagrams"]
    slow_filters = slow["filter_datagrams"]
    normal_filter_streams = normal_filters["by_channel_stage"]
    slow_filter_streams = slow_filters["by_channel_stage"]
    filter_stream_differences: dict[str, Any] = {}
    for stream in sorted(normal_filter_streams.keys() | slow_filter_streams.keys()):
        normal_stream = normal_filter_streams.get(stream, {})
        slow_stream = slow_filter_streams.get(stream, {})
        filter_stream_differences[stream] = {
            "datagram_count": _metric_pair(
                normal_stream.get("datagram_count", 0),
                slow_stream.get("datagram_count", 0),
            ),
            "unique_timestamps": _metric_pair(
                normal_stream.get("unique_timestamps", 0),
                slow_stream.get("unique_timestamps", 0),
            ),
            "unique_coefficient_signatures": _metric_pair(
                normal_stream.get("unique_coefficient_signatures", 0),
                slow_stream.get("unique_coefficient_signatures", 0),
            ),
            "payload_length_mismatches": _metric_pair(
                normal_stream.get("payload_length_mismatches", 0),
                slow_stream.get("payload_length_mismatches", 0),
            ),
        }

    normal_size = normal["file_size_bytes"]
    slow_size = slow["file_size_bytes"]
    normal_count = normal["datagram_count"]
    slow_count = slow["datagram_count"]
    return {
        "file_size_bytes": _metric_pair(normal_size, slow_size),
        "file_size_ratio": slow_size / normal_size if normal_size else None,
        "datagram_count": _metric_pair(normal_count, slow_count),
        "datagram_count_ratio": slow_count / normal_count if normal_count else None,
        "unaccounted_bytes": _metric_pair(
            normal["unaccounted_bytes"],
            slow["unaccounted_bytes"],
        ),
        "datagram_types": type_differences,
        "raw_streams": stream_differences,
        "filter_datagrams": {
            "datagram_count": _metric_pair(
                normal_filters["datagram_count"],
                slow_filters["datagram_count"],
            ),
            "unique_timestamps": _metric_pair(
                normal_filters["unique_timestamps"],
                slow_filters["unique_timestamps"],
            ),
            "by_channel_stage": filter_stream_differences,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal", type=Path, help="Known normally processing RAW file")
    parser.add_argument("slow", type=Path, help="Suspected slow RAW file")
    parser.add_argument("--json-out", type=Path, help="Also write the report to this path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    print(f"Scanning normal file: {args.normal}", file=sys.stderr, flush=True)
    normal = scan_file(args.normal)
    print(f"Scanning suspected slow file: {args.slow}", file=sys.stderr, flush=True)
    slow = scan_file(args.slow)

    report = {
        "normal": normal,
        "slow": slow,
        "comparison": compare_profiles(normal, slow),
    }
    serialized = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
