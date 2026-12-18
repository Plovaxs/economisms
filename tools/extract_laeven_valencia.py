"""Extract Table A1 of the Laeven-Valencia (2026) systemic banking crises database to CSV.

Inputs are the two PDFs the owner downloaded by hand into ``track_t_data/`` (the IMF site
refuses automated downloads):

* ``laeven_valencia_2026_wp26094.pdf``: IMF Working Paper 2026/094; Table A1 is on pages
  27-31 with all six columns on one row.
* ``laeven_valencia_2026_data_file.pdf``: the data file that accompanies the paper, printed
  from Excel; its pages 3-6 hold country, start and end.

Rows come from the paper. Start and end years are then compared with the data file; where the
two disagree the data file wins, and the disagreement is printed and written to the notes file,
so nothing is corrected silently. Blank cells are told apart by column position, not by order.

Usage: python -I tools/extract_laeven_valencia.py track_t_data
Needs ``pdftotext`` (poppler-utils).
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

PAPER = "laeven_valencia_2026_wp26094.pdf"
DATA_FILE = "laeven_valencia_2026_data_file.pdf"
OUTPUT = "laeven_valencia_2026_table_a1.csv"
NOTES = "laeven_valencia_2026_table_a1_notes.json"
COLUMNS = ["output_loss", "fiscal_cost", "peak_liquidity", "peak_npl"]
MISSING = {"…", "..."}
ROW = re.compile(
    r"^\s*(?P<name>\S.*?)\s+(?P<start>(?:19|20)\d\d)\s+(?P<end>(?:19|20)\d\d|…)"
    r"(?P<truncated>\s*5/)?(?P<rest>.*)$"
)


def _text(pdf: Path, first: int, last: int) -> str:
    command = ["pdftotext", "-layout", "-f", str(first), "-l", str(last), str(pdf), "-"]
    # Fixed argument list, no shell; the PDF path is passed as data.
    done = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
    return done.stdout


def _split_name(name: str) -> tuple[str, str]:
    found = re.match(r"^(.*?)\s+(\d)/$", name)
    return (found.group(1), found.group(2)) if found else (name, "")


def paper_rows(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for page in text.split("\f"):
        lines = page.split("\n")
        header = next((line for line in lines if "Fiscal Costs" in line), None)
        if header is None:
            continue
        peaks = [found.start() for found in re.finditer("Peak", header)]
        centres = [
            header.index("Output") + 3,
            header.index("Fiscal") + 7,
            peaks[0] + 4,
            peaks[1] + 4,
        ]
        pending = ""
        for line in lines:
            if line.lstrip().startswith(("1/", "Country", "IMF WORKING", "INTERNATIONAL")):
                pending = ""
                continue
            found = ROW.match(line)
            if found is None:
                stripped = line.strip()
                wrapped = stripped and not re.search(r"\d", stripped) and len(stripped) < 30
                pending = stripped if wrapped and "loss" not in stripped else ""
                continue
            name, footnote = _split_name(f"{pending} {found['name']}".strip())
            pending = ""
            values = dict.fromkeys(COLUMNS, "")
            offset = found.start("rest")
            for token in re.finditer(r"\S+", found["rest"]):
                centre = offset + (token.start() + token.end()) / 2
                column = COLUMNS[min(range(4), key=lambda i: abs(centres[i] - centre))]
                if values[column]:
                    raise SystemExit(f"two values fall in one column: {line!r}")
                values[column] = "" if token.group() in MISSING else token.group()
            rows.append(
                {
                    "country": name,
                    "start": found["start"],
                    "end": "" if found["end"] == "…" else found["end"],
                    "end_truncated_at_5_years": "1" if found["truncated"] else "0",
                    "country_footnote": footnote,
                    **values,
                }
            )
    return rows


def data_file_dates(text: str) -> list[tuple[str, str, str]]:
    dates = []
    for line in text.split("\n"):
        found = ROW.match(line)
        if found:
            name, _ = _split_name(found["name"].strip())
            dates.append((name, found["start"], "" if found["end"] == "…" else found["end"]))
    return dates


def reconcile(
    rows: list[dict[str, str]], dates: list[tuple[str, str, str]]
) -> list[dict[str, str]]:
    if len(rows) != len(dates):
        raise SystemExit(f"paper has {len(rows)} rows, data file {len(dates)}")
    keys = [(row["country"], row["start"], row["end"]) for row in rows]
    only_paper = [key for key in keys if key not in dates]
    only_data = [key for key in dates if key not in keys]
    corrections = []
    for key in only_paper:
        candidates = [d for d in only_data if d[0] == key[0]]
        if len(candidates) != 1:
            raise SystemExit(f"cannot match {key} to the data file")
        row = rows[keys.index(key)]
        row["start"], row["end"] = candidates[0][1], candidates[0][2]
        corrections.append(
            {"country": key[0], "paper": list(key[1:]), "data_file": list(candidates[0][1:])}
        )
    return corrections


def main(folder: Path) -> int:
    rows = paper_rows(_text(folder / PAPER, 27, 31))
    corrections = reconcile(rows, data_file_dates(_text(folder / DATA_FILE, 3, 6)))
    with (folder / OUTPUT).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    notes = {"rows": len(rows), "start_end_taken_from_data_file": corrections}
    (folder / NOTES).write_text(
        json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{len(rows)} rows written to {folder / OUTPUT}")
    for item in corrections:
        print(
            f"start/end differ for {item['country']}: "
            f"paper {item['paper']}, data file {item['data_file']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "track_t_data")))
