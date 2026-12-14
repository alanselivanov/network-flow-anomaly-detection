"""Inventory CIC network-flow CSVs using bounded HTTP byte ranges."""

import argparse
import csv
import io
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from ipaddress import ip_address
from itertools import islice
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


DISTRI = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/"
UNB_MIRROR = "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/"
AWS = "https://cse-cic-ids2018.s3.amazonaws.com/"
AWS_PREFIX = "Processed Traffic Data for ML Algorithms/"
ARCHIVES = {
    "2018_corrected": DISTRI + "CSECICIDS2018_improved.zip",
    "2017_corrected": DISTRI + "CICIDS2017_improved.zip",
    "2017_original_ml_mirror": UNB_MIRROR + "MachineLearningCSV.zip",
    "2017_original_flows_mirror": UNB_MIRROR + "GeneratedLabelledFlows.zip",
}
FIELDS = {
    "flow_id": ("flow id", "flowid"),
    "src_ip": ("src ip", "source ip", "sourceip"),
    "dst_ip": ("dst ip", "destination ip", "destinationip"),
    "src_port": ("src port", "source port", "sourceport"),
    "dst_port": ("dst port", "destination port", "destinationport"),
    "protocol": ("protocol",),
    "timestamp": ("timestamp", "time stamp"),
    "label": ("label",),
    "attempted_category": ("attempted category",),
    "flow_duration": ("flow duration",),
    "fwd_packets": ("total fwd packet", "total fwd packets", "tot fwd pkts"),
    "bwd_packets": ("total bwd packets", "total backward packets", "tot bwd pkts"),
    "fwd_bytes": ("total length of fwd packet", "total length of fwd packets", "totlen fwd pkts"),
    "bwd_bytes": ("total length of bwd packet", "total length of bwd packets", "totlen bwd pkts"),
    "bytes_per_second": ("flow bytes/s", "flow byts/s"),
    "packets_per_second": ("flow packets/s", "flow pkts/s"),
    "flow_iat_mean": ("flow iat mean",),
    "flow_iat_std": ("flow iat std",),
    "packet_length_mean": ("packet length mean", "pkt len mean"),
}


def get_range(url, byte_range):
    request = Request(url, headers={"Range": f"bytes={byte_range}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=25) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or not match:
            raise ValueError(f"Server did not honor Range for {url}")
        start, end, total = map(int, match.groups())
        size = end - start + 1
        if not 0 < size <= 2 * 1024 * 1024:
            raise ValueError(f"Unexpected range size {size} for {url}")
        data = response.read(size + 1)
        if len(data) != size:
            raise ValueError(f"Incomplete range for {url}")
        return start, total, data, response.headers.get("ETag")


class RemoteZip(io.RawIOBase):
    """Seekable view of a public ZIP without downloading the whole archive."""

    def __init__(self, url):
        self.url = url
        self.start, self.size, self.buffer, self.etag = get_range(url, "-65557")
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("Negative file position")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        size = min(size, available) if size >= 0 else available
        if size == 0:
            return b""
        relative = self.position - self.start
        if relative < 0 or relative + size > len(self.buffer):
            end = min(self.size, self.position + max(size, 512 * 1024)) - 1
            self.start, total, self.buffer, etag = get_range(self.url, f"{self.position}-{end}")
            if self.start != self.position or total != self.size or etag != self.etag:
                raise ValueError(f"Archive changed during audit: {self.url}")
            relative = 0
        self.position += size
        return self.buffer[relative:relative + size]


def inspect_csv(stream, limit):
    reader = csv.reader(stream)
    headers = [name.strip() for name in next(reader)]
    lower = [name.casefold() for name in headers]
    positions = {
        name: next((lower.index(alias) for alias in aliases if alias in lower), None)
        for name, aliases in FIELDS.items()
    }
    labels = Counter()
    protocols = Counter()
    issues = Counter()
    time_examples = []
    sources = set()
    destinations = set()
    previous_iso_timestamp = None
    text_fields = ("flow_id", "src_ip", "dst_ip", "timestamp", "label")
    text_names = {alias for key in text_fields for alias in FIELDS[key]}
    numeric_positions = [i for i, name in enumerate(lower) if name not in text_names]
    sampled = 0
    for row in islice(reader, limit):
        sampled += 1
        if len(row) != len(headers):
            issues["wrong_column_count"] += 1
            continue
        if [value.strip() for value in row] == headers:
            issues["repeated_header"] += 1
            continue
        values = {name: row[index].strip() for name, index in positions.items() if index is not None}
        labels.update([values.get("label", "")])
        if "protocol" in values:
            protocols.update([values["protocol"]])
        timestamp = values.get("timestamp")
        if timestamp and timestamp not in time_examples and len(time_examples) < 3:
            time_examples.append(timestamp)
        if timestamp and "attempted_category" in values:
            try:
                parsed = datetime.fromisoformat(timestamp)
            except ValueError:
                issues["invalid_iso_timestamp_rows"] += 1
            else:
                if previous_iso_timestamp is not None and parsed < previous_iso_timestamp:
                    issues["timestamp_decreases_from_previous_row"] += 1
                previous_iso_timestamp = parsed
        for key, unique in (("src_ip", sources), ("dst_ip", destinations)):
            if values.get(key):
                try:
                    unique.add(ip_address(values[key]))
                except ValueError:
                    issues[f"invalid_{key}_rows"] += 1
        for key in ("flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "label"):
            if key in values and not values[key]:
                issues[f"empty_{key}"] += 1
        numbers = {}
        for index in numeric_positions:
            try:
                value = float(row[index])
            except ValueError:
                issues["empty_numeric_cells" if not row[index].strip() else "unparseable_numeric_cells"] += 1
                continue
            if not math.isfinite(value):
                issues["nonfinite_numeric_cells"] += 1
            else:
                numbers[index] = value
        duration = numbers.get(positions["flow_duration"])
        if duration is not None and duration <= 0:
            issues["nonpositive_duration_rows"] += 1
        rate = numbers.get(positions["packets_per_second"])
        fwd = numbers.get(positions["fwd_packets"])
        bwd = numbers.get(positions["bwd_packets"])
        if duration and duration > 0 and rate and rate > 0 and fwd is not None and bwd is not None:
            issues["duration_unit_rows_checked"] += 1
            if math.isclose(rate, (fwd + bwd) * 1_000_000 / duration, rel_tol=0.01):
                issues["duration_microseconds_rows_consistent"] += 1
    return {
        "columns": headers,
        "duplicate_column_names": [name for name, count in Counter(headers).items() if count > 1],
        "field_map": {name: headers[index] if index is not None else None for name, index in positions.items()},
        "rows_sampled": sampled,
        "labels_in_prefix": dict(labels),
        "protocols_in_prefix": dict(protocols),
        "timestamp_examples": time_examples,
        "distinct_src_ips_in_prefix": len(sources) if positions["src_ip"] is not None else None,
        "distinct_dst_ips_in_prefix": len(destinations) if positions["dst_ip"] is not None else None,
        "sample_checks": dict(issues),
    }


def audit_archive(url, limit):
    with RemoteZip(url) as remote, ZipFile(remote) as archive:
        files = []
        for member in archive.infolist():
            if not member.filename.lower().endswith(".csv") or "/._" in member.filename:
                continue
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="") as stream:
                profile = inspect_csv(stream, limit)
            files.append({"name": member.filename, "bytes": member.file_size, "crc32": f"{member.CRC:08x}", **profile})
        if not files:
            raise ValueError(f"Archive contained no CSVs: {url}")
        return {"url": url, "archive_bytes": remote.size, "etag": remote.etag, "files": files}


def audit_aws(limit):
    query = urlencode({"list-type": "2", "prefix": AWS_PREFIX})
    with urlopen(AWS + "?" + query, timeout=25) as response:
        listing = ElementTree.parse(response)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    if listing.findtext("s3:IsTruncated", namespaces=ns) == "true":
        raise ValueError("The S3 listing requires pagination")
    files = []
    for entry in listing.findall("s3:Contents", ns):
        key = entry.findtext("s3:Key", namespaces=ns)
        if not key.lower().endswith(".csv"):
            continue
        url = AWS + quote(key)
        start, size, data, etag = get_range(url, "0-2097151")
        if start != 0:
            raise ValueError(f"Unexpected start offset for {url}")
        complete_lines = data if len(data) == size else data[:data.rfind(b"\n") + 1]
        stream = io.StringIO(complete_lines.decode("utf-8-sig", errors="replace"), newline="")
        files.append({"name": key.removeprefix(AWS_PREFIX), "url": url, "bytes": size, "etag": etag,
                      **inspect_csv(stream, limit)})
    if not files:
        raise ValueError("S3 listing contained no CSVs")
    return {"url": AWS, "prefix": AWS_PREFIX, "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1000, choices=range(1, 2001), metavar="1..2000")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("datasets.audit.json"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as executor:
        jobs = {name: executor.submit(audit_archive, url, args.rows) for name, url in ARCHIVES.items()}
        jobs["2018_original_aws"] = executor.submit(audit_aws, args.rows)
        releases = {}
        for name, job in jobs.items():
            try:
                releases[name] = job.result()
            except (OSError, ValueError, RuntimeError, BadZipFile) as error:
                releases[name] = {"url": ARCHIVES.get(name, AWS), "error": str(error)}
            print(name, len(releases[name].get("files", [])), releases[name].get("error", ""), flush=True)
    args.output.write_text(json.dumps({
        "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample": "Up to the first N CSV records per file after the header. Not a representative sample.",
        "max_rows_per_file": args.rows,
        "releases": releases,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(any("error" in release for release in releases.values()))


if __name__ == "__main__":
    raise SystemExit(main())
