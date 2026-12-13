"""Extract selected PISA 2022 columns from SPSS .sav files into compact Parquet files.

Usage:
    python data/extract_parquet.py [--raw-dir PATH_TO_SAV_FOLDER]
"""

import argparse
import time
from pathlib import Path
import pandas as pd
import pyreadstat


GLOBAL_COLS = (
    ["CNT", "CNTRYID", "CNTSCHID", "CNTSTUID", "OECD", "STRATUM", "ST004D01T", "W_FSTUWT"]
    + [f"PV{i}MATH" for i in range(1, 11)]
    + [f"PV{i}READ" for i in range(1, 11)]
    + [f"PV{i}SCIE" for i in range(1, 11)]
    + [
        "ESCS", "HOMEPOS", "HISCED", "HISEI", "PAREDINT",
        "ANXMAT", "BELONG", "MATHEFF", "MATHPERS",
        "TEACHSUP", "DISCLIM", "FAMSUP", "BULLIED", "FEELSAFE",
        "ICTRES", "ICTHOME", "ICTQUAL",
    ]
)

REP_WEIGHT_COLS = [f"W_FSTURWT{i}" for i in range(1, 81)]

SCHOOL_COLS = [
    "CNT", "CNTSCHID", "OECD", "SCHLTYPE", "STRATIO",
    "EDUSHORT", "STAFFSHORT", "SC001Q01TA", "W_SCHGRNRABWT",
]


def resolve_raw_dir(user_dir: str | None) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    candidates = []
    if user_dir:
        candidates.append(Path(user_dir))
    candidates.extend([
        repo_root / "data" / "raw",
        repo_root.parent,
    ])
    for p in candidates:
        if (p / "CY08MSP_STU_QQQ.sav").exists():
            return p.resolve()
    raise FileNotFoundError(
        "Khong tim thay CY08MSP_STU_QQQ.sav. Hay dat file .sav vao data/raw/ hoac truyen --raw-dir."
    )


def main():
    parser = argparse.ArgumentParser(description="Extract PISA 2022 .sav to .parquet")
    parser.add_argument("--raw-dir", type=str, default=None, help="Thu muc chua file .sav")
    args = parser.parse_args()

    t0 = time.time()
    raw_dir = resolve_raw_dir(args.raw_dir)
    out_dir = Path(__file__).resolve().parent / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    stu_path = raw_dir / "CY08MSP_STU_QQQ.sav"
    sch_path = raw_dir / "CY08MSP_SCH_QQQ.sav"

    # 1. Doc file hoc sinh theo chunk (55 cot toan cau + 80 trong so lap cho rieng VNM)
    print(f"[1/3] Dang doc theo khoi (chunk) tu {stu_path.name} ...")
    all_stu_cols = GLOBAL_COLS + REP_WEIGHT_COLS
    global_chunks = []
    vnm_chunks = []
    total_rows = 0

    for chunk, _ in pyreadstat.read_file_in_chunks(
        pyreadstat.read_sav, str(stu_path), chunksize=100_000, usecols=all_stu_cols
    ):
        total_rows += len(chunk)
        # Chuyen float64 -> float32 cho cac cot PV/chi so de giam RAM nhung giu float64 cho trong so
        global_chunks.append(chunk[GLOBAL_COLS].copy())
        vnm_part = chunk[chunk["CNT"] == "VNM"]
        if len(vnm_part) > 0:
            vnm_chunks.append(vnm_part.copy())
        print(f"  -> Da doc {total_rows:,} dong (VNM tich luy: {sum(len(x) for x in vnm_chunks):,})...")

    df_global = pd.concat(global_chunks, ignore_index=True)
    df_vnm = pd.concat(vnm_chunks, ignore_index=True)

    global_out = out_dir / "pisa2022_global.parquet"
    vnm_out = out_dir / "pisa2022_vnm.parquet"
    df_global.to_parquet(global_out, index=False)
    df_vnm.to_parquet(vnm_out, index=False)

    print(f"[2/3] Da luu {global_out.name}: {df_global.shape} ({global_out.stat().st_size / 1e6:.1f} MB)")
    print(f"      Da luu {vnm_out.name}   : {df_vnm.shape} ({vnm_out.stat().st_size / 1e6:.1f} MB)")

    # 2. Doc file truong hoc
    if sch_path.exists():
        df_sch, _ = pyreadstat.read_sav(str(sch_path), usecols=SCHOOL_COLS)
        sch_out = out_dir / "pisa2022_school.parquet"
        df_sch.to_parquet(sch_out, index=False)
        print(f"[3/3] Da luu {sch_out.name}: {df_sch.shape} ({sch_out.stat().st_size / 1e6:.1f} MB)")

    print(f"Hoan tat trich xuat trong {time.time() - t0:.1f} giay!")


if __name__ == "__main__":
    main()
