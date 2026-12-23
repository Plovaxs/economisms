"""Download the raw files of the track T panels once and record what was downloaded.

Protocol: docs/model_selection/PROTOCOL_PANELS.md, section 4. Each file is saved as served into
`track_t_data/` (not committed: some licences do not allow redistribution), and its address,
licence, size, SHA-256 and download time go into `docs/model_selection/manifests/track_t_data.json`,
which is committed. A file already listed with the same checksum is not fetched again. Nothing here
parses or looks at the values; building the panels is a separate step.

Kaggle needs a token in the environment variable `KAGGLE_API_TOKEN`; it is passed to curl on stdin,
never on the command line, and never written anywhere.
Run with `python -m prometheus.selection.fetch`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "track_t_data"
MANIFEST = ROOT / "docs" / "model_selection" / "manifests" / "track_t_data.json"
AGENT = "Mozilla/5.0 (research data client)"
OECD = "https://sdmx.oecd.org/public/rest/data/"
BLS = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
IMF = "https://api.imf.org/external/sdmx/2.1/data/"
IMF_CSV = "Accept: application/vnd.sdmx.data+csv;version=1.0.0"
OECD_TERMS = "OECD terms and conditions (free reuse with attribution)"
IMF_TERMS = "(c) IMF, terms at imf.org/external/terms.htm (use with attribution, not redistributed)"
# CPI and short rates feed only the exchange-rate inputs (T04, T05), whose data end in 2019. They
# stop at 2020-12 so no file here holds a month of the confirmatory protocol's prospective windows.
INPUTS_END = "2020-12"
FRB = "https://www.federalreserve.gov/"
FRB_TERMS = "Federal Reserve Board publication, public domain (citation requested)"
FOMC_YEARS = (1936, 2020)
FOMC_PAUSE = 1.5
PPI_SERIES = ("WPU00000000", *(f"WPU{n:02d}" for n in range(1, 16)))
PPI_YEARS = (1913, 2026)
# US consumer prices feed the Taylor-rule inputs of T07 and T08. Whole years only (the API takes
# years), ending in 2025: no month of the confirmatory protocol's prospective CPI window (after
# 2026-10) is ever fetched, and 2026 is left out with it.
CPI_SERIES = ("CUUR0000SA0",)
CPI_YEARS = (1913, 2025)
CPI_FILE = "bls_cpi_u_nsa_1913_2025.json"


@dataclass(frozen=True)
class Source:
    name: str
    panels: tuple[str, ...]
    url: str
    licence: str
    kaggle: bool = False
    accept: str | None = None


SOURCES: tuple[Source, ...] = (
    Source(
        "oecd_unemployment_monthly.csv",
        ("T02", "T03", "T14"),
        OECD + "OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,1.0/.UNE_LF_M.PT_LF_SUB._Z.N+Y._T.Y_GE15._Z.M"
        "?dimensionAtObservation=AllDimensions&format=csvfile",
        OECD_TERMS,
    ),
    Source(
        "oecd_qna_real_growth.csv",
        ("T03",),
        OECD + "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD,1.1/all"
        "?dimensionAtObservation=AllDimensions&format=csvfile",
        OECD_TERMS,
    ),
    Source(
        "oecd_cpi_monthly_to_2020.csv",
        ("T04", "T05"),
        OECD + "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/.M.N.CPI.IX._T.N._Z"
        f"?endPeriod={INPUTS_END}&dimensionAtObservation=AllDimensions&format=csvfile",
        OECD_TERMS,
    ),
    Source(
        "oecd_short_rates_monthly_to_2020.csv",
        ("T04", "T05"),
        OECD + "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/.M.IR3TIB.PA....."
        f"?endPeriod={INPUTS_END}&dimensionAtObservation=AllDimensions&format=csvfile",
        OECD_TERMS,
    ),
    Source(
        "census_mrts_1992_present.xlsx",
        ("T14",),
        "https://www.census.gov/retail/mrts/www/mrtssales92-present.xlsx",
        "US government work, public domain",
    ),
    Source(
        "imf_bop_direct_portfolio_quarterly.csv",
        ("T19",),
        IMF + "IMF.STA,BOP,21.0.0/.NNAFANIL_T.D_F+P_F.USD.Q?detail=dataonly",
        IMF_TERMS,
        accept=IMF_CSV,
    ),
    # The USD series of QNEA carry no observations; GDP comes in domestic currency and is turned
    # into dollars with the period-average rate when the panel is built.
    Source(
        "imf_qnea_gdp_domestic_quarterly.csv",
        ("T19",),
        IMF + "IMF.STA,QNEA,7.0.0/.B1GQ.V.NSA.XDC.Q?detail=dataonly",
        IMF_TERMS,
        accept=IMF_CSV,
    ),
    Source(
        "imf_er_per_dollar_quarterly.csv",
        ("T19",),
        IMF + "IMF.STA,ER,4.0.1/.XDC_USD.PA_RT.Q?detail=dataonly",
        IMF_TERMS,
        accept=IMF_CSV,
    ),
    Source(
        "loughran_mcdonald_master_dictionary_1993_2025.csv",
        ("T15",),
        "https://drive.usercontent.google.com/download?id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF"
        "&export=download&confirm=t",
        "Loughran-McDonald (sraf.nd.edu): free for academic research; "
        "commercial use needs a licence",
    ),
    Source(
        "jst_macrohistory_r6.dta",
        ("T09", "T10"),
        "https://www.macrohistory.net/app/download/9834512469/JSTdatasetR6.dta",
        "JST Macrohistory licence: free for non-commercial use, with citation",
    ),
    Source(
        "pastor_stambaugh_liquidity.txt",
        ("T12",),
        "https://faculty.wharton.upenn.edu/wp-content/uploads/2016/11/liq_data_1962_2025.txt",
        "published by the authors for research use, with citation",
    ),
    # The whole H.15 release (daily constant-maturity Treasury yields from 1962, the effective
    # federal funds rate from 1954) as one SDMX archive; preferred to home.treasury.gov's par
    # curve, which holds the same yields from 1990 only.
    Source(
        "frb_h15_release.zip",
        ("T07", "T08", "T14"),
        FRB + "datadownload/Output.aspx?rel=H15&filetype=zip",
        FRB_TERMS,
    ),
    Source(
        "frb_gsw_zero_coupon_daily.csv",
        ("T07",),
        FRB + "data/yield-curve-tables/feds200628.csv",
        FRB_TERMS + "; cite Gurkaynak, Sack and Wright (2007)",
    ),
    Source(
        "frb_fomc_target_changes_recent.htm",
        ("T08",),
        FRB + "monetarypolicy/openmarket.htm",
        FRB_TERMS,
    ),
    Source(
        "frb_fomc_target_changes_archive.htm",
        ("T08",),
        FRB + "monetarypolicy/openmarket_archive.htm",
        FRB_TERMS,
    ),
    Source(
        "frb_fomc_calendars_recent.htm",
        ("T08",),
        FRB + "monetarypolicy/fomccalendars.htm",
        FRB_TERMS,
    ),
    # Every FDIC failure and assistance transaction from 1934 (BankFind API); the Kaggle list
    # (kaggle_fdic_bank_failures.zip) stops in January 2017 and lacks most FSLIC thrift failures.
    Source(
        "fdic_failures_1934_present.json",
        ("T13",),
        "https://api.fdic.gov/banks/failures?fields=CERT,NAME,FAILDATE,RESTYPE,RESTYPE1,SAVR,"
        "CHCLASS1,FIN,QBFASSET,QBFDEP,COST,PSTALP&limit=10000&sort_by=FAILDATE&sort_order=ASC"
        "&format=json",
        "FDIC data, US government work, public domain",
    ),
    Source(
        "kaggle_fx_per_dollar_2000_2019.zip",
        ("T04", "T05"),
        "brunotly/foreign-exchange-rates-per-dollar-20002019",
        "CC0: Public Domain",
        kaggle=True,
    ),
    Source(
        "kaggle_pink_sheet_monthly.zip",
        ("T06", "T01"),
        "danielaijdkx/world-commodity-prices-monthly-pink-sheet",
        "CC BY 4.0 (World Bank Pink Sheet)",
        kaggle=True,
    ),
    Source(
        "kaggle_credit_card_default.zip",
        ("T11",),
        "uciml/default-of-credit-card-clients-dataset",
        "CC0: Public Domain",
        kaggle=True,
    ),
    Source(
        "kaggle_fdic_bank_failures.zip",
        ("T13",),
        "fdic/bank-failures",
        "CC0: Public Domain",
        kaggle=True,
    ),
    Source(
        "kaggle_financial_sentiment.zip",
        ("T15",),
        "sbhatti/financial-sentiment-analysis",
        "CC0: Public Domain",
        kaggle=True,
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


Runner = Callable[[Sequence[str], bytes | None], int]


def _run(command: Sequence[str], stdin: bytes | None) -> int:
    # fixed curl argv, no shell; the variables are addresses from SOURCES and paths under DATA
    return subprocess.run(list(command), input=stdin, check=False).returncode  # noqa: S603


def _curl(
    url: str, target: Path, run: Runner, *, header: str | None = None, data: str | None = None
) -> None:
    command = ["curl", "-sS", "-f", "-L", "--max-time", "600", "-A", AGENT, "-o", str(target)]
    if header is not None:
        command += ["-H", "@-"]
    if data is not None:
        command += ["-H", "Content-Type: application/json", "--data", data]
    code = run([*command, url], header.encode() if header is not None else None)
    if code != 0 or not target.is_file() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"download failed ({code}): {url}")


def fetch_source(source: Source, directory: Path, run: Runner = _run) -> Path:
    target = directory / source.name
    partial = target.with_suffix(target.suffix + ".partial")
    if source.kaggle:
        token = os.environ.get("KAGGLE_API_TOKEN")
        if not token:
            raise RuntimeError("KAGGLE_API_TOKEN is not set")
        url = f"https://www.kaggle.com/api/v1/datasets/download/{source.url}"
        _curl(url, partial, run, header=f"Authorization: Bearer {token}\n")
    elif source.accept is not None:
        _curl(source.url, partial, run, header=source.accept + "\n")
    else:
        _curl(source.url, partial, run)
    partial.replace(target)
    return target


def fetch_bls(
    directory: Path,
    run: Runner,
    series: Sequence[str],
    years: tuple[int, int],
    name: str,
) -> Path:
    """BLS allows ten years per request without a key; the answers are kept together, unparsed."""
    parts = []
    for start in range(years[0], years[1] + 1, 10):
        end = min(start + 9, years[1])
        partial = directory / f"{Path(name).stem}_{start}.json.partial"
        body = json.dumps({"seriesid": list(series), "startyear": str(start), "endyear": str(end)})
        _curl(BLS, partial, run, data=body)
        parts.append(json.loads(partial.read_text(encoding="utf-8")))
        partial.unlink()
    target = directory / name
    target.write_text(json.dumps(parts, indent=1) + "\n", encoding="utf-8")
    return target


def fetch_ppi(directory: Path, run: Runner = _run, years: tuple[int, int] = PPI_YEARS) -> Path:
    return fetch_bls(directory, run, PPI_SERIES, years, "bls_ppi_groups.json")


def fetch_fomc_history(
    directory: Path,
    run: Runner = _run,
    years: tuple[int, int] = FOMC_YEARS,
    pause: float = FOMC_PAUSE,
) -> Path:
    """One page per year of meetings and calls; the pages are kept together, unparsed, in a zip."""
    target = directory / "frb_fomc_historical_pages.zip"
    partial = target.with_suffix(".zip.partial")
    pages = directory / "fomc_pages.partial"
    pages.mkdir(exist_ok=True)
    try:
        for year in range(years[0], years[1] + 1):
            name = f"fomchistorical{year}.htm"
            _curl(FRB + "monetarypolicy/" + name, pages / name, run)
            time.sleep(pause)
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as bundle:
            for year in range(years[0], years[1] + 1):
                name = f"fomchistorical{year}.htm"
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(info, (pages / name).read_bytes())
        partial.replace(target)
    finally:
        shutil.rmtree(pages, ignore_errors=True)
        partial.unlink(missing_ok=True)
    return target


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record(entries: dict[str, Any], name: str, path: Path, **fields: Any) -> None:
    entries[name] = {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "fetched": _now(),
    } | fields


def main(
    argv: Sequence[str] | None = None,
    *,
    directory: Path = DATA,
    manifest: Path = MANIFEST,
    run: Runner = _run,
    pause: float = FOMC_PAUSE,
) -> int:
    wanted = set(argv if argv is not None else sys.argv[1:])
    directory.mkdir(parents=True, exist_ok=True)
    book: dict[str, Any] = (
        json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {"files": {}}
    )
    files: dict[str, Any] = book["files"]
    failures = []
    for source in SOURCES:
        if wanted and source.name not in wanted:
            continue
        here = directory / source.name
        if source.name in files and here.is_file() and sha256(here) == files[source.name]["sha256"]:
            continue
        try:
            path = fetch_source(source, directory, run)
        except RuntimeError as error:
            failures.append(str(error))
            continue
        source_url = f"kaggle:{source.url}" if source.kaggle else source.url
        record(
            files,
            source.name,
            path,
            url=source_url,
            licence=source.licence,
            panels=list(source.panels),
        )
    if not wanted or "bls_ppi_groups.json" in wanted:
        if "bls_ppi_groups.json" not in files or not (directory / "bls_ppi_groups.json").is_file():
            try:
                path = fetch_ppi(directory, run)
                record(
                    files,
                    "bls_ppi_groups.json",
                    path,
                    url=BLS + " (POST, series " + ", ".join(PPI_SERIES) + ")",
                    licence="US government work, public domain",
                    panels=["T01"],
                )
            except RuntimeError as error:
                failures.append(str(error))
    if (not wanted or CPI_FILE in wanted) and (
        CPI_FILE not in files or not (directory / CPI_FILE).is_file()
    ):
        try:
            path = fetch_bls(directory, run, CPI_SERIES, CPI_YEARS, CPI_FILE)
            record(
                files,
                CPI_FILE,
                path,
                url=BLS + f" (POST, series {CPI_SERIES[0]}, {CPI_YEARS[0]}-{CPI_YEARS[1]})",
                licence="US government work, public domain",
                panels=["T07", "T08"],
            )
        except RuntimeError as error:
            failures.append(str(error))
    fomc = "frb_fomc_historical_pages.zip"
    if (not wanted or fomc in wanted) and (fomc not in files or not (directory / fomc).is_file()):
        try:
            path = fetch_fomc_history(directory, run, pause=pause)
            record(
                files,
                fomc,
                path,
                url=FRB + "monetarypolicy/fomchistorical{year}.htm for "
                f"{FOMC_YEARS[0]}-{FOMC_YEARS[1]}",
                licence=FRB_TERMS,
                panels=["T08"],
            )
        except RuntimeError as error:
            failures.append(str(error))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(book, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"{len(files)} files recorded, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
