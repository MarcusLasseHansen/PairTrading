import yfinance as yf
import os
import pandas as pd
import requests

def download_data(settings):
    if not os.path.isdir(settings.data_dir):
        if os.path.isfile(settings.data_dir):
            raise Exception(f"expected path ./{settings.data_dir}/ is a file, unable to proceed")
        print(f"creating directory ./{settings.data_dir}/")
        os.mkdir(settings.data_dir)
    if os.path.isfile(f"{settings.data_dir}/data.csv"): return

    data = yf.download(  tickers=[ticker for bucket in settings.tickers.values() for ticker in bucket]
                         , interval="1d"
                         , start=settings.start_date
                         , end=settings.end_date
                         , auto_adjust=False
                       )

    data = data.dropna(how="all",axis="columns")
    data = data.dropna(how="any",axis="index")
    data.to_csv(f"{settings.data_dir}/data.csv")


def get_data(settings):
    if not os.path.isfile(f"{settings.data_dir}/data.csv"):
        raise Exception(f"\nAttempted to import {settings.data_dir}/data.csv, it is not a file")
    temp_data = pd.read_csv(f"{settings.data_dir}/data.csv",header=[0, 1], index_col=0, parse_dates=True)
    close_data = temp_data["Adj Close"]
    open_data = temp_data["Open"] * (temp_data["Adj Close"] / temp_data["Close"])
    volume_data = temp_data["Volume"] * temp_data["Close"]
    return close_data,open_data,volume_data

def download_rates(settings):
    if os.path.isfile(f"{settings.data_dir}/rates.csv"):
        return

    key = settings.fred_api_key

    rates = {}
    #DFF = FRED series for fed funds effective rate for USD
    #DGS3MO FRED series for 3-month T-bill (what i use as risk free rate)
    for name in ["DFF", "DGS3MO"]:
        try:
            req = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": name, "api_key": key, "file_type": "json"},
                timeout=30,
            )
            req.raise_for_status()
            obs = pd.DataFrame(req.json()["observations"])
            obs["date"] = pd.to_datetime(obs["date"])
            rates[name] = pd.to_numeric(obs.set_index("date")["value"], errors="coerce")
        except (requests.RequestException, ValueError, KeyError) as error:
            raise Exception("Download rates failed:", error)
    pd.DataFrame(rates).loc[settings.start_date:settings.end_date].to_csv(f"{settings.data_dir}/rates.csv")

def get_rates(dates, settings):
    rates = pd.read_csv(f"{settings.data_dir}/rates.csv", index_col=0, parse_dates=True) / 100
    for name in ["DFF", "DGS3MO"]:
        published = rates[name].dropna()
        if published.index[0] > dates[0] or published.index[-1] < dates[-1] - pd.Timedelta(days=7):
            raise Exception(f"{settings.data_dir}/rates.csv has {name} from {published.index[0].date()} to {published.index[-1].date()}, the backtest has dates from {dates[0].date()} to {dates[-1].date()}.")

    days = pd.date_range(dates[0], dates[-1])
    rates = rates.reindex(rates.index.union(days)).ffill().reindex(days)
    return rates["DFF"], rates["DGS3MO"].reindex(dates)

def download_benchmarks(settings):
    if os.path.isfile(f"{settings.data_dir}/benchmarks.csv"): return
    data = yf.download(  tickers=settings.benchmark_tickers
                         , interval="1d"
                         , start=settings.start_date
                         , end=settings.end_date
                         , auto_adjust=True
                       )
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=settings.benchmark_tickers[0])
    close[settings.benchmark_tickers].to_csv(f"{settings.data_dir}/benchmarks.csv")

def get_benchmarks(dates, settings):
    prices = pd.read_csv(f"{settings.data_dir}/benchmarks.csv", index_col=0, parse_dates=True)
    return prices[list(settings.benchmark_tickers)].reindex(dates)
