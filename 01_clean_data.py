"""Step 2: Clean the raw data into one monthly panel.

Inputs  (data/raw/): French 5-factor zip, French 3-factor zip, French 49-industry zip,
                    FRED USREC csv
Outputs: data/processed/monthly_panel.csv
         data/processed/ff3_official.csv  (official 3 factors, same months as the panel)
         results/missing_by_industry.csv
"""
import io
import zipfile

import pandas as pd

RAW = "data/raw"
FIRST_MONTH = pd.Period("1963-07", freq="M")   # first month of the 5 factors
MISSING_CODES = [-99.99, -999]

# Sample choice (see the explanation printed at the end):
#   "start_later"   -> keep all 49 industries, start when none is missing
#   "drop_missing"  -> keep July 1963 start, drop industries with missing months
SAMPLE_RULE = "start_later"


def read_french_table(zip_path, title=None):
    """Read one table from a French CSV inside a zip.

    title=None reads the first table; otherwise the table right after the line
    containing `title`. Returns a DataFrame indexed by monthly Period.
    """
    with zipfile.ZipFile(zip_path) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = 0 if title is None else next(i for i, l in enumerate(lines) if title in l)
    header = next(i for i in range(start, len(lines)) if lines[i].startswith(","))
    body = []
    for line in lines[header + 1:]:
        if not line.strip():          # a blank line ends the table
            break
        body.append(line)
    df = pd.read_csv(io.StringIO("\n".join([lines[header]] + body)), index_col=0)
    df.columns = df.columns.str.strip()
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m").to_period("M")
    return df


# ---- 1. Load ---------------------------------------------------------------
factors = read_french_table(f"{RAW}/F-F_Research_Data_5_Factors_2x3_CSV.zip")
industries = read_french_table(f"{RAW}/49_Industry_Portfolios_CSV.zip",
                               title="Average Value Weighted Returns -- Monthly")
usrec = pd.read_csv(f"{RAW}/USREC.csv", parse_dates=["observation_date"])
usrec = usrec.set_index(usrec["observation_date"].dt.to_period("M"))["USREC"]

print(f"Factors:    {factors.index[0]} to {factors.index[-1]}, columns {list(factors.columns)}")
print(f"Industries: {industries.index[0]} to {industries.index[-1]}, {industries.shape[1]} industries")
print(f"USREC:      {usrec.index[0]} to {usrec.index[-1]}")

# ---- 2. Missing values -----------------------------------------------------
industries = industries.mask(industries.isin(MISSING_CODES))
assert not factors.isin(MISSING_CODES).any().any(), "factor table has missing codes"

rows = []
for name in industries.columns:
    miss = industries.index[industries[name].isna()]
    if len(miss) > 0:
        rows.append({"industry": name,
                     "missing_months_total": len(miss),
                     "first_missing": str(miss.min()), "last_missing": str(miss.max()),
                     "missing_from_1963_07": int((miss >= FIRST_MONTH).sum())})
missing = pd.DataFrame(rows)
missing.to_csv("results/missing_by_industry.csv", index=False)
print("\nIndustries with missing months (full history from 1926):")
print(missing.to_string(index=False))

# ---- 3. Merge by month, percent -> decimal, excess returns -----------------
factors = factors / 100
industries = industries / 100
common = factors.index.intersection(industries.index).intersection(usrec.index)
common = common[common >= FIRST_MONTH]
factors, industries, usrec = factors.loc[common], industries.loc[common], usrec.loc[common]
excess = industries.sub(factors["RF"], axis=0)

# ---- 4. Final sample -------------------------------------------------------
late = missing[missing["missing_from_1963_07"] > 0]
first_full = excess.dropna().index.min()       # first month with all 49 present
if SAMPLE_RULE == "start_later":
    keep_rows = excess.index >= first_full
    excess = excess.loc[keep_rows]
    factors, usrec = factors.loc[keep_rows], usrec.loc[keep_rows]
else:
    excess = excess.drop(columns=late["industry"])
assert not excess.isna().any().any(), "missing values remain in the final sample"

# Compare the two options so the choice is documented with real numbers.
n_all = len(common)
n_late = int((common >= first_full).sum())
n_ind = industries.shape[1]
print(f"\nIndustries still missing months after {FIRST_MONTH}: {list(late['industry'])}")
print(f"  Option A (start later, keep {n_ind}):  {n_late} months x {n_ind} = {n_late * n_ind} obs")
print(f"  Option B (drop them, keep {n_ind - len(late)}):  {n_all} months x {n_ind - len(late)} = "
      f"{n_all * (n_ind - len(late))} obs")
print(f"  Chosen: SAMPLE_RULE = '{SAMPLE_RULE}'")

# ---- 5. Save ---------------------------------------------------------------
panel = pd.concat([factors, usrec.rename("USREC"), excess], axis=1)
panel.index = panel.index.to_timestamp().strftime("%Y-%m")
panel.index.name = "date"
panel.to_csv("data/processed/monthly_panel.csv", float_format="%.6g")

# ---- 6. Official 3-factor file (robustness check only) ---------------------
# Its Mkt-RF, SMB, HML are built slightly differently from the 5-factor file,
# so we keep them in a separate file instead of mixing them into the panel.
ff3 = read_french_table(f"{RAW}/F-F_Research_Data_Factors_CSV.zip") / 100
ff3.index = ff3.index.to_timestamp().strftime("%Y-%m")
ff3 = ff3.reindex(panel.index)[["Mkt-RF", "SMB", "HML", "RF"]]
assert not ff3.isna().any().any(), "official 3-factor file is missing panel months"
ff3.index.name = "date"
ff3.to_csv("data/processed/ff3_official.csv", float_format="%.6g")
print(f"Saved data/processed/ff3_official.csv: {len(ff3)} months")
print(f"\nSaved data/processed/monthly_panel.csv: {panel.index[0]} to {panel.index[-1]}, "
      f"{len(panel)} months, {excess.shape[1]} industries, "
      f"{int(panel['USREC'].sum())} recession months")
