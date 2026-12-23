import yfinance as yf
import os
import pandas as pd
import requests

def download_data(settings):
    """
    Download, align, and clean ticker universe outputting to f"{settings.data_dir}/data.csv

    Downloads the data from the tickers in settings and cleans up any
    missing dates. These tickers are assumed to be only missing a few dates
    such as weekends and holidays. It will however aggressively drop any
    dates missing in one ticker for the rest.

    Parameters
    ----------
       settings : Settings
          Class containing settings for the calculation
    Returns
    ----------
       None
    """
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
                         , auto_adjust=True
                       )

    data = data.dropna(how="all",axis="columns")
    data = data.dropna(how="any",axis="index")
    data.to_csv(f"{settings.data_dir}/data.csv")


def get_data(settings):
    """
    Loads data from f"{settings.data_dir}/data.csv" to memory.

    The data is assumed to be written to from download_data.

    Parameters
    ----------
       None
    Returns
    ----------
       tuple(Pandas.DataFrame, Pandas.DataFrame, Pandas.DataFrame)
          Returns three dataframes for the daily price at closing,
          daily price at open, and daily volume data respectively.
    """
    if not os.path.isfile(f"{settings.data_dir}/data.csv"):
        raise Exception(f"\nAttempted to import {settings.data_dir}/data.csv, it is not a file")
    temp_data = pd.read_csv(f"{settings.data_dir}/data.csv",header=[0, 1], index_col=0, parse_dates=True)
    close_data = temp_data["Close"]
    open_data = temp_data["Open"]
    volume_data = temp_data["Volume"]
    return close_data,open_data,volume_data

def download_rates(settings):
    """
    Download the rates series from the FRED API (https://api.stlouisfed.org/)

    Parameters
    ----------
       settings : Settings
          Class containing settings
    Returns
    ----------
       None
    """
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
    """
    Load the interest rates on each date from f"{settings.data_dir}/rates.csv

    The last published rate carries forward over weekends and holidays.

    Parameters
    ----------
       dates : Pandas.DatetimeIndex
          Trading days of the backtest
       settings : Settings
          Class containing settings
    Returns
    ----------
       tuple(Pandas.Series, Pandas.Series)
          The benchmark rate on every calendar dayx
    """
    rates = pd.read_csv(f"{settings.data_dir}/rates.csv", index_col=0, parse_dates=True) / 100
    for name in ["DFF", "DGS3MO"]:
        published = rates[name].dropna()
        if published.index[0] > dates[0] or published.index[-1] < dates[-1] - pd.Timedelta(days=7):
            raise Exception(f"{settings.data_dir}/rates.csv has {name} from {published.index[0].date()} to {published.index[-1].date()}, the backtest has dates from {dates[0].date()} to {dates[-1].date()}.")

    days = pd.date_range(dates[0], dates[-1])
    rates = rates.reindex(rates.index.union(days)).ffill().reindex(days)
    return rates["DFF"], rates["DGS3MO"].reindex(dates)

def download_benchmarks(settings):
    """
    Download the benchmark tickers used for alpha and beta to f"{settings.data_dir}/benchmarks.csv
    Kept in a separate file from f"{settings.data_dir}/data.csv so benchmarks aren't traded

    Parameters
    ----------
       settings : Settings
          Class containing settings
    Returns
    ----------
       None
    """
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
    """
    Load f"{settings.data_dir}/benchmarks.csv on relavant dates

    Parameters
    ----------
       dates : Pandas.DatetimeIndex
          Trading days of the backtest
       settings : Settings
          Class containing settings
    Returns
    ----------
       Pandas.DataFrame
          Adjusted close of each benchmark ticker
    """
    prices = pd.read_csv(f"{settings.data_dir}/benchmarks.csv", index_col=0, parse_dates=True)
    return prices[list(settings.benchmark_tickers)].reindex(dates)
