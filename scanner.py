"""
After-Hours Move Scanner

Scans a broad universe of US stocks (S&P 500 + NASDAQ 100) for
after-hours price moves of ±5% or more vs. the regular session close.

Data source: Yahoo Finance via yfinance (free, no API key required)

Usage:
    pip install yfinance pandas numpy requests beautifulsoup4 lxml anthropic
    python3 scanner.py
"""

import os
import smtplib
import time
from datetime import datetime
from email.mime.text import MIMEText
from typing import Optional

import anthropic
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MOVE_THRESHOLD    = 0.05   # 5% minimum after-hours move
RATE_LIMIT_SEC    = 0.25   # pause between yfinance calls
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GMAIL_ADDRESS     = os.environ.get("GMAIL_ADDRESS", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")


# ---------------------------------------------------------------------------
# Stock universe — S&P 500 + NASDAQ 100
# ---------------------------------------------------------------------------

def get_sp500() -> list[dict]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; afterhours-scanner/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    stocks = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if len(cells) >= 4:
            stocks.append({
                "symbol":  cells[0].text.strip().replace(".", "-"),
                "name":    cells[1].text.strip(),
                "sector":  cells[2].text.strip(),
            })
    return stocks


def get_nasdaq100() -> list[dict]:
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; afterhours-scanner/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    stocks = []
    for table in soup.find_all("table", {"class": "wikitable"}):
        headers_row = table.find("tr")
        if not headers_row:
            continue
        headers_text = [th.text.strip().lower() for th in headers_row.find_all(["th", "td"])]
        if "ticker" not in headers_text and "symbol" not in headers_text:
            continue
        sym_idx  = next((i for i, h in enumerate(headers_text) if h in ("ticker", "symbol")), None)
        name_idx = next((i for i, h in enumerate(headers_text) if "company" in h or "name" in h), None)
        if sym_idx is None:
            continue
        for row in table.find_all("tr")[1:]:
            cells = row.find_all("td")
            if len(cells) > sym_idx:
                sym  = cells[sym_idx].text.strip().replace(".", "-")
                name = cells[name_idx].text.strip() if name_idx and len(cells) > name_idx else ""
                if sym:
                    stocks.append({"symbol": sym, "name": name, "sector": "NASDAQ 100"})
    return stocks


def get_universe() -> list[dict]:
    print("Building stock universe (S&P 500 + NASDAQ 100)...")
    sp500   = get_sp500()
    ndq100  = get_nasdaq100()
    seen    = {s["symbol"] for s in sp500}
    combined = sp500[:]
    for s in ndq100:
        if s["symbol"] not in seen:
            combined.append(s)
            seen.add(s["symbol"])
    print(f"Universe: {len(combined)} unique US stocks.")
    return combined


# ---------------------------------------------------------------------------
# After-hours check
# ---------------------------------------------------------------------------

def check_afterhours(stock: dict) -> Optional[dict]:
    sym = stock["symbol"]
    try:
        ticker = yf.Ticker(sym)
        fi = ticker.fast_info

        reg_price  = getattr(fi, "regular_market_price", None)
        post_price = getattr(fi, "post_market_price", None)

        if reg_price is None or post_price is None:
            return None
        if reg_price == 0:
            return None

        pct = (post_price - reg_price) / reg_price

        if abs(pct) < MOVE_THRESHOLD:
            return None

        return {
            "symbol":     sym,
            "name":       stock["name"],
            "sector":     stock["sector"],
            "reg_close":  round(reg_price, 2),
            "ah_price":   round(post_price, 2),
            "pct_change": round(pct * 100, 2),
            "direction":  "UP ▲" if pct > 0 else "DOWN ▼",
        }
    except Exception as e:
        print(f"  [{sym}] error: {e}")
        return None


# ---------------------------------------------------------------------------
# Claude AI analysis
# ---------------------------------------------------------------------------

def claude_analysis(results: list[dict], scan_time: str) -> str:
    if not ANTHROPIC_API_KEY:
        return "Claude analysis unavailable — ANTHROPIC_API_KEY not set."

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    if not results:
        prompt = (
            f"An after-hours stock scanner ran at {scan_time} and found NO US stocks "
            f"with after-hours moves of ±5% or more. Write a brief 2-sentence market note."
        )
    else:
        rows = "\n".join(
            f"- {r['symbol']} ({r['name']}, {r['sector']}): "
            f"{r['direction']} {r['pct_change']:+.1f}%  "
            f"close ${r['reg_close']} → AH ${r['ah_price']}"
            for r in sorted(results, key=lambda x: abs(x["pct_change"]), reverse=True)
        )
        prompt = (
            f"An after-hours scanner ran at {scan_time} and found {len(results)} US stock(s) "
            f"moving ±5% or more after hours:\n\n{rows}\n\n"
            f"Write a concise trading-focused analysis (3-5 sentences): likely catalysts "
            f"(earnings, FDA, news), sector patterns, and which moves look most significant "
            f"for tomorrow's open. Keep it practical for a trader."
        )

    try:
        msg = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except Exception as e:
        return f"Claude analysis unavailable: {e}"


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

def send_email(subject: str, body: str) -> None:
    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        print("Email skipped — GMAIL_ADDRESS or GMAIL_APP_PASSWORD not set.")
        return
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"]    = GMAIL_ADDRESS
    msg["To"]      = GMAIL_ADDRESS
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
            server.sendmail(GMAIL_ADDRESS, GMAIL_ADDRESS, msg.as_string())
        print("Email sent.")
    except Exception as e:
        print(f"Email failed: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_scan():
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M ET")
    print(f"\nAfter-Hours Move Scanner — {scan_time}")
    print(f"Threshold: ±{MOVE_THRESHOLD*100:.0f}% vs. regular session close\n")

    universe = get_universe()
    results  = []
    total    = len(universe)

    for i, stock in enumerate(universe, 1):
        sym = stock["symbol"]
        print(f"[{i:3d}/{total}] {sym:<6}", end=" ", flush=True)
        result = check_afterhours(stock)
        time.sleep(RATE_LIMIT_SEC)
        if result:
            results.append(result)
            print(f"{'▲' if result['pct_change'] > 0 else '▼'}  {result['pct_change']:+.1f}%  "
                  f"${result['reg_close']} → ${result['ah_price']}")
        else:
            print("—")

    # ---- Claude analysis ----
    print("\nGenerating Claude AI analysis...")
    analysis = claude_analysis(results, scan_time)

    # ---- Save CSV ----
    out_path = f"afterhours_scan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    cols = ["symbol", "name", "sector", "reg_close", "ah_price", "pct_change", "direction"]
    df = pd.DataFrame(results, columns=cols) if results else pd.DataFrame(columns=cols)
    if not df.empty:
        df = df.sort_values("pct_change", key=abs, ascending=False)
    df.to_csv(out_path, index=False)

    # ---- Print summary ----
    print("\n" + "=" * 78)
    print(f"  AFTER-HOURS MOVERS (±5%+) — {scan_time}")
    print("=" * 78)
    if df.empty:
        print("  No stocks moved ±5% or more after hours.")
    else:
        print(df[["symbol", "name", "sector", "reg_close", "ah_price", "pct_change", "direction"]].to_string(index=False))
    print("\nCLAUDE AI ANALYSIS:")
    print(analysis)
    print("=" * 78)

    # ---- Write summary for email ----
    with open("scan_summary.txt", "w") as f:
        f.write(f"After-Hours Move Scanner — {scan_time}\n")
        f.write(f"Threshold: ±{MOVE_THRESHOLD*100:.0f}% | Universe: S&P 500 + NASDAQ 100\n\n")
        if df.empty:
            f.write("No stocks moved ±5% or more after hours.\n\n")
        else:
            f.write(f"{len(results)} stock(s) matched:\n\n")
            f.write(df[["symbol", "name", "sector", "reg_close", "ah_price", "pct_change", "direction"]].to_string(index=False))
            f.write("\n\n")
        f.write("--- CLAUDE AI ANALYSIS ---\n")
        f.write(analysis)

    print(f"\nSaved → {out_path}")

    with open("scan_summary.txt") as f:
        summary = f.read()
    send_email(f"After-Hours Movers (±5%+) — {scan_time}", summary)

    return results


if __name__ == "__main__":
    run_scan()
