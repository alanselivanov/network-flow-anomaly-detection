"""Clean the audited archives, create per-day Parquet files and report the splits."""

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import duckdb

from download_data import RELEASES, ROOT, verify_archive


SPLIT_ENDS = {
    "2017_corrected": ("2017-07-03", "2017-07-04", "2017-07-05"),
    "2018_corrected": ("2018-02-15", "2018-02-16", "2018-02-20"),
}
INTEGER_FIELDS = {
    "src_port", "dst_port", "protocol", "attempted_category_raw",
    "duration_us", "fwd_packets", "bwd_packets",
}
NUMBER_FIELDS = {
    "fwd_payload_bytes", "bwd_payload_bytes", "flow_iat_mean_us",
    "flow_iat_std_us", "packet_payload_mean_bytes",
}
SPLIT_ROLES = {
    "train": "is_benign",
    "dev": "is_benign for Autoencoder early stopping, is_benign OR is_attack for labeled metrics",
    "calibration": "is_benign",
    "test": "is_benign OR is_attack for primary metrics, attempted rows for separate metrics",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sql_text(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_column(name):
    return '"' + name.replace('"', '""') + '"'


def capture_date(release, member):
    if release == "2017_corrected":
        weekdays = ("monday", "tuesday", "wednesday", "thursday", "friday")
        return date(2017, 7, 3) + timedelta(days=weekdays.index(Path(member).stem))
    day, month, year = map(int, re.search(r"(\d{2})-(\d{2})-(\d{4})\.csv$", member).groups())
    return date(year, month, day)


def assign_split(release, day):
    return next((split for split, end in zip(SPLIT_ROLES, SPLIT_ENDS[release]) if day.isoformat() <= end), "test")


def type_expression(field, column):
    raw = sql_column(column)
    if field in INTEGER_FIELDS:
        return f"CASE WHEN regexp_full_match(trim({raw}), '[+-]?[0-9]+') THEN try_cast({raw} AS BIGINT) END"
    if field in NUMBER_FIELDS:
        return f"try_cast({raw} AS DOUBLE)"
    if field == "flow_start_utc":
        return f"try_cast({raw} AS TIMESTAMP)"
    return f"nullif(trim({raw}), '')"


def scan_csv(db, csv_path, schema, columns):
    """Parse a whole CSV without inferring column types from a small sample."""
    fields = schema["source_fields"]
    projections = [f"{type_expression(key, spec['column'])} AS {key}" for key, spec in fields.items()]
    parser_types = ", ".join(f"{sql_text(name)}: 'VARCHAR'" for name in columns)
    # The export row number and labels do not identify a physical observation.
    source_payload = ", ".join(
        f"coalesce({sql_column(name)}, chr(30))"
        for name in columns if name not in {"id", "Label", "Attempted Category"}
    )
    db.execute(f"""
        CREATE TEMP TABLE scanned AS
        SELECT try_cast(id AS BIGINT) AS source_row,
               {", ".join(projections)},
               md5_number(concat_ws(chr(31), {source_payload})) AS observation_hash
        FROM read_csv({sql_text(csv_path.as_posix())}, columns = {{{parser_types}}},
                      auto_detect = false, header = true, delim = ',', quote = '"', escape = '"',
                      store_rejects = true, rejects_limit = 0, max_line_size = 65536)
    """)
    return db.sql("SELECT count(DISTINCT line) FROM reject_errors").fetchone()[0]


def classify_rows(db, day, schema):
    """Validate metadata and model inputs. Preserve labels for traceability."""
    nonnegative = " AND ".join(f"coalesce(isfinite({key}) AND {key} >= 0, false)"
                               for key in schema["baseline_model_inputs"])
    groups = []
    for name, ports in schema["context"]["port_groups_for_pilot"].items():
        groups.append(f"WHEN dst_port IN ({', '.join(map(str, ports))}) THEN {sql_text(name)}")
    next_day = day + timedelta(days=1)
    db.execute(f"""
        CREATE TEMP TABLE classified AS
        SELECT *,
            CASE
                WHEN label_raw IS NULL OR lower(label_raw) = 'needmanuallabel'
                     OR attempted_category_raw IS NULL OR attempted_category_raw NOT BETWEEN -1 AND 6 THEN 'unknown'
                WHEN attempted_category_raw >= 0 OR contains(lower(label_raw), 'attempted') THEN 'attempted'
                WHEN lower(label_raw) = 'benign' THEN 'benign'
                ELSE 'attack'
            END AS label_status,
            CASE
                WHEN source_row IS NULL OR flow_start_utc IS NULL OR src_ip IS NULL OR dst_ip IS NULL
                    THEN 'invalid_identity_or_time'
                WHEN NOT ({nonnegative}) THEN 'invalid_baseline_input'
                WHEN flow_start_utc::DATE <> DATE '{day}'
                     OR duration_us >= epoch_us(TIMESTAMP '{next_day}') - epoch_us(flow_start_utc)
                    THEN 'outside_capture_day'
                ELSE 'valid'
            END AS row_status,
            CASE
                WHEN protocol IS NULL OR protocol NOT IN (6, 17) OR dst_port IS NULL
                     OR dst_port NOT BETWEEN 1 AND 65535 THEN NULL
                {" ".join(groups)}
                ELSE 'other'
            END AS dst_port_group
        FROM scanned
    """)
    db.execute("DROP TABLE scanned")


def deduplicate(db):
    """Remove repeated exporter observations and quarantine conflicting labels."""
    db.execute("""
        CREATE TEMP TABLE ranked AS
        SELECT *,
            row_number() OVER (PARTITION BY observation_hash ORDER BY source_row) AS repeat_rank,
            min(label_key) OVER (PARTITION BY observation_hash)
                <> max(label_key) OVER (PARTITION BY observation_hash) AS label_conflict
        FROM (
            SELECT *, lower(coalesce(label_raw, '')) || ':' ||
                      coalesce(attempted_category_raw::VARCHAR, '') AS label_key
            FROM classified
            WHERE row_status = 'valid'
        )
    """)


def write_parquet(db, target, release, member, day, split, schema):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".parquet.tmp")
    window = schema["optional_derived_inputs"]["history_window_seconds_for_pilot"] * 1_000_000
    db.execute(f"""
        COPY (
            WITH flows AS (
                SELECT * EXCLUDE (row_status, repeat_rank, label_conflict, label_key, observation_hash),
                       epoch_us(flow_start_utc) + duration_us AS flow_end_us
                FROM ranked
                WHERE repeat_rank = 1 AND NOT label_conflict
            )
            SELECT {sql_text(release)} AS dataset,
                   {sql_text(member)} AS source_file,
                   DATE '{day}' AS capture_date,
                   '{split}' AS split,
                   * EXCLUDE (flow_end_us),
                   make_timestamp(flow_end_us) AS flow_end_proxy_utc,
                   label_status = 'benign' AS is_benign,
                   label_status = 'attack' AS is_attack,
                   (fwd_payload_bytes + bwd_payload_bytes) * 1000000 / nullif(duration_us, 0) AS payload_bytes_per_second,
                   (fwd_packets + bwd_packets) * 1000000.0 / nullif(duration_us, 0) AS packets_per_second,
                   count(*) OVER history AS prior_flow_count,
                   count(DISTINCT dst_ip) OVER history AS unique_dst_ip_count,
                   count(DISTINCT dst_port) FILTER (WHERE dst_port BETWEEN 1 AND 65535) OVER history AS unique_dst_port_count
            FROM flows
            WINDOW history AS (
                PARTITION BY src_ip ORDER BY flow_end_us
                RANGE BETWEEN {window} PRECEDING AND 1 PRECEDING
            )
        ) TO {sql_text(temporary.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)
    """)
    temporary.replace(target)


def get_quality(db, csv_rejections):
    status = dict(db.sql("SELECT row_status, count(*) FROM classified GROUP BY 1").fetchall())
    repeats, conflicts = db.sql("""
        SELECT count(*) FILTER (WHERE repeat_rank > 1 AND NOT label_conflict),
               count(*) FILTER (WHERE label_conflict)
        FROM ranked
    """).fetchone()
    return {
        "parsed": sum(status.values()),
        "csv_rejected": csv_rejections,
        "invalid_identity_or_time": status.get("invalid_identity_or_time", 0),
        "invalid_baseline_input": status.get("invalid_baseline_input", 0),
        "outside_capture_day": status.get("outside_capture_day", 0),
        "duplicate_removed": repeats,
        "conflicting_label_removed": conflicts,
        "saved": status.get("valid", 0) - repeats - conflicts,
    }


def get_summary(db, parquet):
    db.execute(f"CREATE VIEW saved AS SELECT * FROM read_parquet({sql_text(parquet.as_posix())})")
    counts = dict(db.sql("SELECT label_status, count(*) FROM saved GROUP BY 1 ORDER BY 1").fetchall())
    labels = db.sql("""
        SELECT label_raw, attempted_category_raw, label_status, count(*)
        FROM saved GROUP BY ALL ORDER BY 3, 1, 2
    """).fetchall()
    contexts = db.sql("""
        SELECT protocol, dst_port_group, count(*) FILTER (WHERE is_benign), count(*)
        FROM saved GROUP BY 1, 2 ORDER BY 1, 2
    """).fetchall()
    min_start, max_end, zero, with_history = db.sql("""
        SELECT min(flow_start_utc), max(flow_end_proxy_utc),
               count(*) FILTER (WHERE duration_us = 0),
               count(*) FILTER (WHERE prior_flow_count > 0)
        FROM saved
    """).fetchone()
    return {
        "label_status_counts": counts,
        "labels": [dict(zip(("label", "attempted_category", "status", "rows"), row)) for row in labels],
        "contexts": [dict(zip(("protocol", "dst_port_group", "benign", "rows"), row)) for row in contexts],
        "first_start_utc": min_start.isoformat() if min_start else None,
        "last_end_proxy_utc": max_end.isoformat() if max_end else None,
        "zero_duration": zero,
        "flows_with_prior_history": with_history,
    }


def prepare_day(archive, file_info, release, schema, work, threads, memory, rebuild):
    member = file_info["name"]
    day = capture_date(release, member)
    split = assign_split(release, day)
    target = ROOT / "data" / "prepared" / release / split / f"{day}.parquet"
    receipt = target.with_suffix(".json")
    if not rebuild and target.exists() and receipt.exists():
        report = read_json(receipt)
        if report["source_crc32"] == file_info["crc32"] and report["parquet_bytes"] == target.stat().st_size:
            print(f"{release} {day} {split}: reused {report['quality']['saved']:,} rows", flush=True)
            return report
    print(f"{release} {day} {split}: reading {member}", flush=True)
    csv_path = work / f"{day}.csv"
    try:
        with archive.open(member) as source, csv_path.open("wb") as local:
            shutil.copyfileobj(source, local, length=8 * 1024 * 1024)
        with duckdb.connect(config={"threads": threads, "memory_limit": memory,
                                    "temp_directory": str(work / "spill"),
                                    "preserve_insertion_order": False}) as db:
            rejections = scan_csv(db, csv_path, schema, file_info["columns"])
            csv_path.unlink()
            classify_rows(db, day, schema)
            deduplicate(db)
            quality = get_quality(db, rejections)
            db.execute("DROP TABLE classified")
            print(f"{release} {day}: {quality['saved']:,} rows after validation, computing history", flush=True)
            write_parquet(db, target, release, member, day, split, schema)
            db.execute("DROP TABLE ranked")
            summary = get_summary(db, target)
        if sum(summary["label_status_counts"].values()) != quality["saved"]:
            raise ValueError(f"Parquet row count mismatch: {target}")
        report = {
            "dataset": release,
            "source_file": member,
            "source_crc32": file_info["crc32"],
            "capture_date": str(day),
            "split": split,
            "parquet": target.relative_to(ROOT).as_posix(),
            "parquet_bytes": target.stat().st_size,
            "quality": quality,
            **summary,
        }
        write_json(receipt, report)
        print(f"{release} {day}: verified {quality['saved']:,} rows", flush=True)
        return report
    finally:
        csv_path.unlink(missing_ok=True)


def prepare_release(release, audited, schema, args):
    archive_path = ROOT / "data" / "raw" / audited["url"].rsplit("/", 1)[-1]
    verify_archive(archive_path, audited)
    directory = ROOT / "data" / "prepared" / release
    report_path = directory / "dataset_report.json"
    work = ROOT / "data" / "work" / release
    work.mkdir(parents=True, exist_ok=True)
    files = sorted(audited["files"], key=lambda info: capture_date(release, info["name"]))
    reports = []
    with ZipFile(archive_path) as archive:
        for info in files[:args.max_days]:
            reports.append(prepare_day(archive, info, release, schema, work, args.threads, args.memory, args.rebuild))
    coverage = {}
    aggregate_quality = Counter()
    for day in reports:
        aggregate_quality.update(day["quality"])
    for split in SPLIT_ROLES:
        selected = [day for day in reports if day["split"] == split]
        counts = Counter()
        for day in selected:
            counts.update(day["label_status_counts"])
        coverage[split] = {"days": [day["capture_date"] for day in selected], "status_counts": dict(counts)}
    complete = len(reports) == len(files)
    if complete:
        if any(not coverage[split]["status_counts"].get("benign") for split in SPLIT_ROLES):
            raise ValueError(f"{release} has a split without benign traffic")
        if not coverage["test"]["status_counts"].get("attack"):
            raise ValueError(f"{release} test split has no attack traffic")
    report_path = report_path if complete else report_path.with_name("preview_report.json")
    write_json(report_path, {
        "dataset": release,
        "complete": complete,
        "source_url": audited["url"],
        "archive_bytes": audited["archive_bytes"],
        "archive_etag": audited["etag"],
        "duckdb_version": duckdb.__version__,
        "history_window_seconds": schema["optional_derived_inputs"]["history_window_seconds_for_pilot"],
        "model_input_columns": schema["baseline_model_inputs"],
        "split_roles": SPLIT_ROLES,
        "split_coverage": coverage,
        "quality": dict(aggregate_quality),
        "days": reports,
    })
    print(f"{release}: report {report_path.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=RELEASES, action="append")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", default="3GB")
    parser.add_argument("--max-days", type=int, help="Limit a preview to the first N capture days")
    parser.add_argument("--rebuild", action="store_true", help="Recalculate completed day files")
    args = parser.parse_args()
    if args.max_days is not None and args.max_days < 1:
        parser.error("--max-days must be positive")
    audit = read_json(ROOT / "audit" / "datasets.audit.json")["releases"]
    schema = read_json(ROOT / "audit" / "flow_schema.json")
    for release in args.release or RELEASES:
        prepare_release(release, audit[release], schema, args)


if __name__ == "__main__":
    main()
