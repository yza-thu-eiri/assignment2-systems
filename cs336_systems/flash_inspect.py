"""Export instruction-level evidence from existing FA2 Nsight Compute reports.

No CUDA kernels are launched. Use the same ncu version that generated reports.
Run: python -m cs336_systems.flash_inspect <flash_ncu_directory>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
from pathlib import Path

OPCODE_METRICS = (
    "sass__inst_executed_per_opcode",
    "sass__inst_executed_per_opcode_with_modifier_all",
    "sass__inst_executed_per_opcode_with_modifier_selective",
    "sass__thread_inst_executed_true_per_opcode",
    "sass__thread_inst_executed_true_per_opcode_with_modifier_all",
    "sass__thread_inst_executed_true_per_opcode_with_modifier_selective",
)


def ncu_import(ncu: str, report: Path, *options: str) -> str:
    result = subprocess.run(
        [ncu, "--import", str(report), *options], capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(f"{report.name}: {result.stderr}\n{result.stdout}")
    return result.stdout


def extract_opcodes(raw: str) -> dict:
    # NCU raw CSV has a header, a units row and one row per kernel launch.
    # Preserve instance correlation IDs verbatim rather than guessing their
    # format or confusing dynamic counts with static source occurrences.
    rows = list(csv.reader(io.StringIO(raw)))
    start = next((i for i, row in enumerate(rows)
                  if "Kernel Name" in row and "ID" in row), None)
    if start is None:
        raise ValueError("No NCU raw CSV header found")
    header = rows[start]
    results = []
    for row in rows[start + 2:]:
        if len(row) != len(header):
            continue
        record = dict(zip(header, row))
        if "flash_forward_kernel" not in record.get("Kernel Name", ""):
            continue
        results.append({key: record[key] for key in OPCODE_METRICS if key in record})
    if not results or not any(results):
        raise ValueError("No FA2 opcode metrics available in the report")
    return {"metrics": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--head-dims", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()
    ncu = shutil.which(args.ncu)
    if ncu is None:
        raise SystemExit("ncu not found; use --ncu /path/to/ncu")
    reports = [(d, args.directory / f"d{d}.ncu-rep") for d in args.head_dims]
    for _, report in reports:
        if not report.is_file():
            raise SystemExit(f"Missing existing report: {report}")
    output = args.directory / "instruction_analysis"
    output.mkdir(exist_ok=True)
    for d, report in reports:
        print(f"Exporting d={d}: {report.name}", flush=True)
        sass = ncu_import(ncu, report, "--page", "source", "--print-source", "sass")
        (output / f"d{d}_sass.txt").write_text(sass)
        raw = ncu_import(ncu, report, "--page", "raw", "--csv",
                         "--print-metric-instances", "details")
        try:
            opcodes = extract_opcodes(raw)
        except ValueError as exc:
            # Keep evidence for diagnosis if the installed ncu formats
            # instance metrics differently.
            (output / f"d{d}_instances_raw.csv").write_text(raw)
            print(f"Warning: {exc}; saved full raw export.", flush=True)
        else:
            (output / f"d{d}_opcodes.json").write_text(
                json.dumps(opcodes, indent=2) + "\n")
        # PTX may not be embedded in a native report. SASS remains the
        # authoritative instruction stream in that case.
        try:
            ptx = ncu_import(ncu, report, "--page", "source", "--print-source", "ptx")
            (output / f"d{d}_ptx.txt").write_text(ptx)
        except RuntimeError as exc:
            (output / f"d{d}_ptx_unavailable.txt").write_text(str(exc))
    print(f"Done: {output}", flush=True)


if __name__ == "__main__":
    main()
