"""Download monthly production of Pennsylvania unconventional gas wells from the PA DEP
Oil and Gas Production report (https://greenport.pa.gov/ReportExtracts/OG/OilGasWellProdReport),
the same public source the Physics-SIMS-TS paper uses. Keeps four columns per month.

Run:  .venv/bin/python download_pa.py 2016-01 2023-12
Output: data/raw/YYYY-MM.csv (permit, start date, gas in Mcf, operating days)
"""
import csv, io, re, sys, time, urllib.parse, urllib.request, http.cookiejar
from datetime import datetime

BASE = "https://greenport.pa.gov/ReportExtracts/OG/"
first, last = sys.argv[1], sys.argv[2]
jar = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
opener.addheaders = [("User-Agent", "Mozilla/5.0 (research download)")]

page = opener.open(BASE + "OilGasWellProdReport", timeout=60).read().decode("utf-8", "ignore")
token = re.search(r'name="__RequestVerificationToken" type="hidden" value="([^"]+)"', page).group(1)
sel = page[page.find('id="RptPeriodsid"'):]
sel = sel[:sel.find("</select>")]
periods = {}
for pid, label in re.findall(r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)', sel):
    m = re.match(r"(\w{3}) (\d{4}) \(PRODUCTION: Unconventional wells\)", label)
    if m:
        periods[datetime.strptime(m.group(1) + " " + m.group(2), "%b %Y").strftime("%Y-%m")] = pid

for ym in sorted(p for p in periods if first <= p <= last):
    out = f"data/raw/{ym}.csv"
    try:
        open(out).close(); continue  # already downloaded
    except FileNotFoundError:
        pass
    data = urllib.parse.urlencode({"__RequestVerificationToken": token, "RptPeriodsid": periods[ym],
                                   "Operator": "", "perNum": ""}).encode()
    for attempt in range(3):
        try:
            raw = opener.open(BASE + "ExportOGProdReport", data=data, timeout=300).read().decode("utf-8", "ignore")
            break
        except Exception as e:
            print(ym, "retry", attempt + 1, e); time.sleep(10)
    else:
        print(ym, "FAILED"); continue
    rows = csv.DictReader(io.StringIO(raw))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["permit", "start", "gas_mcf", "days"])
        n = 0
        for r in rows:
            w.writerow([r["PERMIT_NUM"], r["PRODUCTION_PERIOD_START_DATE"], r["GAS_QUANTITY"], r["GAS_OPERATING_DAYS"]]); n += 1
    print(ym, n, "wells", flush=True)
    time.sleep(2)
