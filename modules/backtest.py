import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from statsmodels.api import OLS, add_constant
from .trading_rules import frozen_z

def sharpe_ratio(port_return, annual_riskfree_rate):
    daily_rf = (1 + annual_riskfree_rate) ** (1 / 252) - 1
    excess_ret = port_return - daily_rf
    if len(excess_ret) < 2 or excess_ret.std(ddof=1) == 0:
        return np.nan
    return (252**0.5) * excess_ret.mean() / excess_ret.std(ddof=1)

@dataclass
class Position:
    long_shares: int
    short_shares: int
    long_ticker: str
    short_ticker: str
    entry_signal_date: pd.Timestamp
    entry_fill_date: pd.Timestamp
    entry_signal: int
    buy_price: float = 0.0
    half_life: float = 0.0
    entry_fee: float = 0.0
    entry_spread: float = 0.0
    entry_gross: float = 0.0
    entry_alpha: float = 0.0
    entry_beta: float = 0.0
    entry_standard_deviation: float = 0.0
    entry_mean_spread: float = 0.0
    entry_z_score: float = 0.0
    borrow_cost: float = 0.0

@dataclass
class Trade:
    long_ticker: str
    short_ticker: str
    entry_signal: int
    entry_signal_date: pd.Timestamp
    entry_fill_date: pd.Timestamp
    exit_signal_date: pd.Timestamp
    exit_fill_date: pd.Timestamp
    days_held: int
    raw_pnl: float
    fees: float
    borrow_cost: float
    reason: str
    half_life: float
    exit_z: float = np.nan
    spread_cost: float = 0.0
    bucket: str = ""
    entry_alpha: float = 0.0
    entry_beta: float = 0.0
    entry_standard_deviation: float = 0.0
    entry_mean_spread: float = 0.0
    entry_z_score: float = 0.0

    @property
    def calendar_days_held(self):
        return (self.exit_fill_date - self.entry_fill_date).days

    @property
    def pnl_after_fees(self):
        return self.raw_pnl - self.fees - self.spread_cost

    @property
    def pnl_after_borrow(self):
        return self.pnl_after_fees - self.borrow_cost

class TradeLog:
    """
    Costs are always recorded here, even when the portfolio flags stop them from
    being charged to cash, so every cost basis can be compared on any run.
    "raw"  -> before costs
    "fees" -> after fees, bid-ask spread, and commissions
    "net"  -> after fees, commissions, spread, and borrow interest
    """
    #TODO: fix the shady bases and columns below, have to think of pretty code design
    trade_log_cols = ["bucket", "long_ticker", "short_ticker", "entry_signal",
                      "entry_signal_date", "entry_fill_date", "exit_signal_date", "exit_fill_date",
                      "days_held", "calendar_days_held", "half_life", "raw_pnl", "fees", "spread_cost", "borrow_cost", "pnl_after_fees",
                      "pnl_after_borrow", "reason", "exit_z", "entry_standard_deviation", "entry_mean_spread", "entry_z_score", "entry_alpha", "entry_beta"]
    pnl_bases = {"raw": "raw_pnl", "fees": "pnl_after_fees", "net": "pnl_after_borrow"}

    def __init__(self):
        self.trades = []

    def record(self, trade):
        self.trades.append(trade)

    def __len__(self):
        return len(self.trades)

    def __iter__(self):
        return iter(self.trades)

    def to_df(self):
        return pd.DataFrame([{c: getattr(t, c) for c in self.trade_log_cols} for t in self.trades],
                            columns=self.trade_log_cols)

    def pnl(self, basis="net"):
        return pd.Series([getattr(t, self.pnl_bases[basis]) for t in self.trades], dtype=float)

    def winrate(self, basis="net"):
        pnl = self.pnl(basis)
        return (pnl > 0).mean() if len(pnl) else np.nan

    def profit_factor(self, basis="net"):
        pnl = self.pnl(basis)
        wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0.0].sum()
        if losses == 0:
            return np.inf if wins > 0 else np.nan
        return wins / losses

    def holding_periods(self):
        return pd.Series([t.days_held for t in self.trades], dtype=float)

    def total_fees(self):
        return sum(t.fees for t in self.trades)

    def total_spread_cost(self):
        return sum(t.spread_cost for t in self.trades)

    def total_borrow_cost(self):
        return sum(t.borrow_cost for t in self.trades)

    def by_reason(self, basis="net"):
        col = self.pnl_bases[basis]
        return self.to_df().groupby("reason")[col].agg(
            trades="count", winrate=lambda s: (s > 0.0).mean(), avg_pnl="mean")

class Portfolio:
    def __init__(self, dates, benchmark_rates, risk_free_rates, benchmark_prices, settings):
        self.cash = settings.initial_capital
        self.initial_capital = settings.initial_capital
        self.positions = {}
        self.trading_dates = pd.DatetimeIndex(dates)
        self.last_exit_signal_date = {}
        self.max_open_trades = settings.max_pairs
        self.settings = settings
        self.get_bucket = {ticker: bucket for bucket, tickers in settings.tickers.items() for ticker in tickers}
        self.risk_free_rates = risk_free_rates
        self.benchmark_prices = benchmark_prices

        #Backtest accuracy settings
        self.accrue_interest = settings.accrue_interest #Do we earn interest on uninvested money
        self.pay_fees = settings.pay_fees #Do we pay fees and commissions
        self.pay_loan_interest = settings.pay_loan_interest #Do we pay interest on loaned money for shorting a stock
        self.pay_spread = settings.pay_spread # do we pay the bid-ask spread on fills?
        self.half_spread = settings.spread_bps / 2 / 10000
        #Broker commissions modelled after IBKR Pro - Fixed
        self.comm = 0.005 # understood as: commissions * share amount
        self.comm_min_order = 1.0 # 1 usd per order
        self.comm_max_pct = 0.01 # 1% of trades

        #regulatory fees assumed stationary
        self.rf_sec = 0.0000206 #notional - SEC Transaction Fee
        self.rf_taf = 0.000195 #quantity - FINRA Trading Activity Fee
        self.rf_cat = 0.000003 #quantity - FINRA Consolidated Audit Trail Fees

        #Interest on non-invested portfolio modelled after IBKR Pro
        self.benchmark_rates = benchmark_rates # annual rate for every calendar day
        self.interest = 0.005     # cash above $10k
        self.short_interest = 0.0125    # short proceeds above $100k
        self.last_interest_update = dates[0]

        #These rates are assuming that we have liquid tickers, our volume*price filter should
        #handle that. I could not find historical data for this, so this is a rough estimation.
        self.loan_rate = 0.005 # 0.5%

        #per-trade metrics in the trade log, entire portfolio tracking in the curves below
        self.trade_log = TradeLog()
        self.max_drawdown = 0.0
        self.peak_value = settings.initial_capital
        self.max_drawdown_no_int = 0.0
        self.peak_value_no_int = settings.initial_capital
        self.cash_interest_earned = 0.0
        self._prev_equity = settings.initial_capital
        self._prev_interest_earned = 0.0
        self._no_int_equity = settings.initial_capital

        self.equity_curve = pd.Series(index=dates)
        self.equity_no_int_curve = pd.Series(index=dates)
        self.strategy_return_curve = pd.Series(index=dates, dtype=float)
        self.cash_curve = pd.Series(index=dates)
        self.gross_exposure_curve = pd.Series(index=dates)
        self.gross_dollars_curve = pd.Series(index=dates)
        self.net_exposure_curve = pd.Series(index=dates)
        self.cumulative_return = pd.Series(index=dates)

        self.equity_curve.name = "equity"
        self.equity_no_int_curve.name = "equity_no_interest"
        self.cash_curve.name = "cash"
        self.gross_exposure_curve.name = "gross_exposure"
        self.gross_dollars_curve.name = "gross_dollars"
        self.net_exposure_curve.name = "net_exposure"
        self.cumulative_return.name = "cumulative_return"

    def calc_sell_fees(self, quantity, price):
        #sells
        return self.rf_sec * quantity * price + self.rf_taf * quantity

    def calc_cat(self, quantity):
        #buys and sells
        return self.rf_cat * quantity

    def calc_comm(self, quantity, price):
        if quantity == 0:
            return 0.0
        comm = max(quantity * self.comm, self.comm_min_order)
        return min(comm, self.comm_max_pct * quantity * price)

    def calc_open_fees(self, long_qty, long_px, short_qty, short_px):
        return (self.calc_comm(long_qty, long_px)
                + self.calc_comm(short_qty, short_px)
                + self.calc_sell_fees(short_qty, short_px)
                + self.calc_cat(long_qty)
                + self.calc_cat(short_qty))

    def calc_close_fees(self, long_qty, long_px, short_qty, short_px):
        return (self.calc_comm(long_qty, long_px)
                + self.calc_comm(short_qty, short_px)
                + self.calc_sell_fees(long_qty, long_px)
                + self.calc_cat(long_qty)
                + self.calc_cat(short_qty))

    def calc_spread_cost(self, long_qty, long_px, short_qty, short_px):
        return self.half_spread * (long_qty * long_px + short_qty * short_px)


    def open_position(self,
                      pair,
                      long_ticker,
                      short_ticker,
                      beta,
                      signal_date,
                      fill_date,
                      fill_price,
                      last_close,
                      signal,
                      half_life,
                      entry_alpha,
                      entry_beta,
                      entry_standard_deviation,
                      entry_mean_spread,
                      entry_z_score):
        if self.settings.hl_filter or self.settings.halflife_time_stoploss:
            if not np.isfinite(half_life) or half_life <= 0:
                print("Invalid half-life passed", pair, signal_date, signal)
                return
        if self.max_open_trades > len(self.positions):
            value_of_trade = min(
                self.equity(last_close) * self.settings.gross_leverage / self.max_open_trades,
                self.cash
            )
            if value_of_trade <= 0:
                return
            dollar_long = value_of_trade / (1 + beta)
            dollar_short = beta * dollar_long
            stocks_long = int(dollar_long / fill_price[long_ticker])
            stocks_short = int(dollar_short / fill_price[short_ticker])
            if stocks_long <= 0 or stocks_short <= 0:
                return

            #assumes that we can short a position quickly and that it never declines the short
            self.cash -= stocks_long * fill_price[long_ticker]
            self.cash += stocks_short * fill_price[short_ticker]

            buy_price = stocks_long * fill_price[long_ticker] - stocks_short * fill_price[short_ticker]
            entry_gross = (
                abs(stocks_long * fill_price[long_ticker])
                + abs(stocks_short * fill_price[short_ticker])
            )

            entry_fee = self.calc_open_fees(stocks_long, fill_price[long_ticker],
                                             stocks_short, fill_price[short_ticker])
            if self.pay_fees:
                self.cash -= entry_fee

            entry_spread = self.calc_spread_cost(stocks_long, fill_price[long_ticker], stocks_short, fill_price[short_ticker])
            if self.pay_spread:
                self.cash -= entry_spread

            self.positions[pair] = Position(
                long_shares=stocks_long, short_shares=stocks_short,
                long_ticker=long_ticker, short_ticker=short_ticker,
                entry_signal_date=signal_date, entry_fill_date=fill_date,
                entry_signal=signal, buy_price=buy_price,
                half_life=half_life, entry_fee=entry_fee, entry_spread=entry_spread,
                entry_gross=entry_gross, entry_alpha=entry_alpha, entry_beta=entry_beta,
                entry_standard_deviation=entry_standard_deviation,
                entry_mean_spread=entry_mean_spread,
                entry_z_score=entry_z_score
            )


    def close_position(self, pair, fill_price, signal_date, fill_date, reason="reversion", exit_z=np.nan):
        pos = self.positions.pop(pair)
        self.last_exit_signal_date[pair] = signal_date

        long_px = fill_price[pos.long_ticker]
        short_px = fill_price[pos.short_ticker]
        exit_value = pos.long_shares * long_px - pos.short_shares * short_px
        self.cash += exit_value

        exit_fees = self.calc_close_fees(pos.long_shares, long_px, pos.short_shares, short_px)
        if self.pay_fees:
            self.cash -= exit_fees

        exit_spread = self.calc_spread_cost(pos.long_shares, long_px, pos.short_shares, short_px)
        if self.pay_spread:
            self.cash -= exit_spread

        self.trade_log.record(Trade(
            long_ticker=pos.long_ticker,
            short_ticker=pos.short_ticker,
            entry_signal=pos.entry_signal,
            entry_signal_date=pos.entry_signal_date,
            entry_fill_date=pos.entry_fill_date,
            exit_signal_date=signal_date,
            exit_fill_date=fill_date,
            days_held = int(self.trading_dates.get_loc(fill_date) - self.trading_dates.get_loc(pos.entry_fill_date)),
            raw_pnl=exit_value - pos.buy_price,
            fees=pos.entry_fee + exit_fees,
            borrow_cost=pos.borrow_cost,
            reason=reason,
            half_life=pos.half_life,
            exit_z=exit_z,
            spread_cost = pos.entry_spread + exit_spread,
            bucket=self.get_bucket[pos.long_ticker],
            entry_alpha = pos.entry_alpha,
            entry_beta = pos.entry_beta,
            entry_standard_deviation = pos.entry_standard_deviation,
            entry_mean_spread = pos.entry_mean_spread,
            entry_z_score = pos.entry_z_score
        ))

    def return_on_gross(self):
        gross_no_int = (self.gross_exposure_curve * self.equity_no_int_curve).dropna()
        pnl = self.equity_no_int_curve.dropna().iloc[-1] - self.initial_capital
        years = len(gross_no_int) / 252
        if years == 0 or gross_no_int.mean() <= 0:
            return np.nan
        return pnl / gross_no_int.mean() / years

    def unrealized_value(self, prices):
        value = 0.0
        for position in self.positions.values():
            value += position.long_shares * prices[position.long_ticker]
            value -= position.short_shares * prices[position.short_ticker]
        return value

    def equity(self, prices):
        return self.cash + self.unrealized_value(prices)

    #fix such that it updates properly every day
    def update_interest(self, last_close, date):
        for day in pd.date_range(self.last_interest_update, periods=(date-self.last_interest_update).days):
            if self.accrue_interest: delta_cash = self.calculate_interest(last_close, day)
            else: delta_cash = 0
            self.cash_interest_earned += delta_cash
            for pos in self.positions.values():
                daily_borrow = self.daily_borrow_cost(pos, last_close)
                pos.borrow_cost += daily_borrow
                if self.pay_loan_interest:
                    delta_cash -= daily_borrow
            self.cash += delta_cash
        self.last_interest_update = date

    def short_market_value(self, prices):
        return sum(p.short_shares * prices[p.short_ticker] for p in self.positions.values())

    #102% of prior close, rounded up to the nearest dollar per share
    def short_settle_price(self, last_close, ticker):
        return np.ceil(1.02 * last_close[ticker])

    def short_collateral(self, last_close):
        return sum(pos.short_shares * self.short_settle_price(last_close, pos.short_ticker)
                   for pos in self.positions.values())

    #modelled after ibkr
    def daily_borrow_cost(self, pos, last_close):
        return pos.short_shares * self.short_settle_price(last_close, pos.short_ticker) * self.loan_rate / 360

    #modelled after ibkr pro plan
    def calculate_interest(self, last_close, day):
        benchmark = self.benchmark_rates.at[day]
        nav = max(min(self.equity(last_close) / 100_000, 1.0), 0.0)
        short_coll = self.short_collateral(last_close)
        long_cash = self.cash - short_coll
        cash_int = max(long_cash - 10_000, 0) * max(benchmark - self.interest, 0)
        # short proceeds earn interest only on collateral above the first $100k
        short_int = max(short_coll - 100_000, 0) * max(benchmark - self.short_interest, 0)
        return (cash_int + short_int) * nav / 360

    def trade_log_df(self):
        return self.trade_log.to_df()

    def update_max_drawdown(self, equity, equity_no_int):
        if equity > self.peak_value:
            self.peak_value = equity
        elif self.peak_value > 0:
            drawdown = (self.peak_value - equity) / self.peak_value * 100
            self.max_drawdown = max(self.max_drawdown, drawdown)
        if equity_no_int > self.peak_value_no_int:
            self.peak_value_no_int = equity_no_int
        elif self.peak_value_no_int > 0:
            dd_no_int = (self.peak_value_no_int - equity_no_int) / self.peak_value_no_int * 100
            self.max_drawdown_no_int = max(self.max_drawdown_no_int, dd_no_int)

    def cash_consistency(self):
        pnl = self.equity_curve.dropna().diff()
        if pnl.empty:
            return np.nan
        if len(self.equity_curve.dropna()):
            pnl.iloc[0] = self.equity_curve.dropna().iloc[0] - self.initial_capital
        if pnl.sum() <= 0:
            return np.nan
        return pnl.max() / pnl.sum()

    def exposure(self, prices):
        long_val = 0.0
        short_val = 0.0
        for pos in self.positions.values():
            long_val += pos.long_shares * prices[pos.long_ticker]
            short_val += pos.short_shares * prices[pos.short_ticker]
        equity = self.equity(prices)
        if equity <= 0:
            return np.nan, np.nan
        return (long_val + short_val) / equity, (long_val - short_val) / equity

    def print_metrics(self, interest):
        g, n = self.gross_exposure_curve.dropna(), self.net_exposure_curve.dropna()
        trades = self.trade_log
        held = trades.holding_periods()
        years = len(self.equity_no_int_curve.dropna()) / 252
        gross = self.gross_dollars_curve.dropna()
        strategy_pnl = self.equity_no_int_curve.dropna().iloc[-1] - self.initial_capital
        winners = sorted([p for p in trades.pnl("net") if p > 0], reverse=True)
        if winners:
            half_profit = sum(winners) * 0.50
            running = 0.0
            top_50_count = 0
            for w in winners:
                running += w
                top_50_count += 1
                if running >= half_profit:
                    break
        else:
            top_50_count = 0
        cagr_incl_int = ((self.equity_curve.dropna().iloc[-1] / self.initial_capital) ** (1 / years) - 1) * 100 if years > 0 and self.equity_curve.dropna().iloc[-1] > 0 else np.nan
        cagr_excl_int = ((self.equity_no_int_curve.dropna().iloc[-1] / self.initial_capital) ** (1 / years) - 1) * 100 if years > 0 and self.equity_no_int_curve.dropna().iloc[-1] > 0 else np.nan
        print("Total trades:", len(trades))
        print("Winrate (raw):", trades.winrate("raw"))
        print("Winrate (after fees):", trades.winrate("fees"))
        print("Winrate (after fees + borrow):", trades.winrate("net"))
        print("Profit factor (after fees + borrow):", trades.profit_factor("net"))
        print("Avg pnl per trade (after fees + borrow):", trades.pnl("net").mean())
        print("Amount of trades making up 50% of profits:", top_50_count)
        print("Total fees:", trades.total_fees())
        print("Total spread cost:", trades.total_spread_cost())
        print("Total borrow cost:", trades.total_borrow_cost())
        print("Average holding period (trading days):", held.mean())
        print("Max and min holding period (trading days):", held.max(), held.min())
        print("CAGR (incl. interest, %):", cagr_incl_int)
        print("CAGR (excl. interest, %):", cagr_excl_int)
        print("Max Drawdown (incl. interest, %):", self.max_drawdown)
        print("Max Drawdown (excl. interest, %):", self.max_drawdown_no_int)
        print("Calmar ratio (incl. interest):", (cagr_incl_int / self.max_drawdown) if self.max_drawdown > 0 else np.nan)
        print("Calmar ratio (excl. interest):", (cagr_excl_int / self.max_drawdown_no_int) if self.max_drawdown_no_int > 0 else np.nan)
        print("Avg gross exposure:", g.mean())
        print("Max gross exposure:", g.max())
        print("Avg net exposure:", n.mean())
        print("Avg gross deployed:", gross.mean())
        print("Strategy P&L excluding interest:", strategy_pnl)
        if years > 0:
            print("Yearly return on total equity, no interest:", strategy_pnl / self.initial_capital / years)
            print("Yearly return on avg gross deployed, no interest:",self.return_on_gross())
        if interest:
            print("Sharpe ratio:", sharpe_ratio(self.equity_curve.pct_change(),self.risk_free_rates))
        else:
            print("Sharpe ratio:", sharpe_ratio(self.equity_curve.pct_change(),0))
        print("Sharpe ratio excluding interest:", sharpe_ratio(self.strategy_return_curve,0))
        print("Time in market:", (g > 0).mean())
        print("Cash consistency:", str(self.cash_consistency() * 100) + "%")
        print("Calmar ratio:", ((self.equity_no_int_curve.dropna().iloc[-1] / self.initial_capital) ** (1 / years) - 1)*100/self.max_drawdown)
        if self.positions:
            open_fees = sum(p.entry_fee for p in self.positions.values())
            open_spread = sum(p.entry_spread for p in self.positions.values())
            open_borrow = sum(p.borrow_cost for p in self.positions.values())
            print(f"Open positions at end (excluded from trade log): {len(self.positions)} "
                  f"(entry fees={open_fees:.2f}, entry spread={open_spread:.2f}, accrued borrow={open_borrow:.2f})")
        self.alpha_beta()

    def record_metrics(self,date,price):
        cur_equity = self.equity(price)
        interest_today = self.cash_interest_earned - self._prev_interest_earned
        daily_trading_pnl = (cur_equity - self._prev_equity) - interest_today
        daily_trading_ret = daily_trading_pnl / self._prev_equity if self._prev_equity > 0 else 0.0
        self._no_int_equity *= (1.0 + daily_trading_ret)
        self._prev_equity = cur_equity
        self._prev_interest_earned = self.cash_interest_earned

        self.update_max_drawdown(cur_equity, self._no_int_equity)
        self.equity_curve.at[date] = cur_equity
        self.equity_no_int_curve.at[date] = round(self._no_int_equity, 6)
        self.strategy_return_curve.at[date] = daily_trading_ret
        self.gross_exposure_curve.at[date], self.net_exposure_curve.at[date] = self.exposure(price)
        self.gross_dollars_curve.at[date] = self.gross_exposure_curve.at[date] * cur_equity
        self.cash_curve.at[date] = self.cash
        self.cumulative_return.at[date] = (cur_equity / self.initial_capital) - 1

    def stop_loss(self, signal_date, check_price, fill_date, fill_price, dates, z_scores, signal_close_data):
        stopped = []
        now = dates.get_loc(signal_date)
        if self.settings.halflife_time_stoploss:
            for (ticker_x, ticker_y), pos in list(self.positions.items()):
                pair = (ticker_x,ticker_y)
                if now - dates.get_loc(pos.entry_signal_date) >= self.settings.max_halflife_time * pos.half_life:
                    exit_z = frozen_z(signal_close_data[ticker_x], signal_close_data[ticker_y],
                                      pos.entry_alpha, pos.entry_beta,
                                      pos.entry_mean_spread, pos.entry_standard_deviation
                                      ) if self.settings.freeze_at_trade else z_scores[(ticker_x, ticker_y)]
                    self.close_position((ticker_x,ticker_y), fill_price, signal_date, fill_date, reason="time_stoploss", exit_z=exit_z)
                    stopped.append((ticker_x,ticker_y))

        if self.settings.abs_time_stoploss:
            for (ticker_x, ticker_y), pos in list(self.positions.items()):
                pair = (ticker_x,ticker_y)
                if now - dates.get_loc(pos.entry_signal_date) >= self.settings.abs_time_max_days:
                    exit_z = frozen_z(signal_close_data[ticker_x], signal_close_data[ticker_y],
                                      pos.entry_alpha, pos.entry_beta,
                                      pos.entry_mean_spread, pos.entry_standard_deviation
                                      ) if self.settings.freeze_at_trade else z_scores[(ticker_x, ticker_y)]
                    self.close_position((ticker_x,ticker_y), fill_price, signal_date, fill_date, reason="abs_time_stoploss", exit_z=exit_z)
                    stopped.append((ticker_x,ticker_y))

        if self.settings.disaster_stoploss:
            for (ticker_x,ticker_y), pos in list(self.positions.items()):
                pair = (ticker_x,ticker_y)
                if pair in stopped: continue
                exit_z = frozen_z(signal_close_data[ticker_x], signal_close_data[ticker_y],
                                  pos.entry_alpha, pos.entry_beta,
                                  pos.entry_mean_spread, pos.entry_standard_deviation
                                  ) if self.settings.freeze_at_trade else z_scores[(ticker_x, ticker_y)]
                long_px = check_price[pos.long_ticker]
                short_px = check_price[pos.short_ticker]
                fees = pos.entry_fee + self.calc_close_fees(pos.long_shares, long_px, pos.short_shares, short_px)
                spread = pos.entry_spread + self.calc_spread_cost(pos.long_shares, long_px, pos.short_shares, short_px)
                pnl = ((pos.long_shares * long_px - pos.short_shares * short_px) - pos.buy_price) - fees - spread - pos.borrow_cost
                #print(f"{pnl: .4f} {pos.entry_gross: .4f} {pnl/pos.entry_gross: .4f} {signal_date} {(signal_date-pos.entry_signal_date).days}")
                if pnl/pos.entry_gross <= -self.settings.max_disaster:
                    self.close_position(pair, fill_price, signal_date, fill_date, reason="disaster_stoploss", exit_z=exit_z)
                    stopped.append((ticker_x,ticker_y))

        if self.settings.divergence_stop_loss:
            for (ticker_x, ticker_y), pos in list(self.positions.items()):
                pair = (ticker_x,ticker_y)
                if pair in stopped: continue
                exit_z = frozen_z(signal_close_data[ticker_x], signal_close_data[ticker_y],
                                  pos.entry_alpha, pos.entry_beta,
                                  pos.entry_mean_spread, pos.entry_standard_deviation
                                  ) if self.settings.freeze_at_trade else z_scores[(ticker_x, ticker_y)]
                if (exit_z - pos.entry_z_score) * pos.entry_signal >= self.settings.divergence_sigma:
                    self.close_position(pair, fill_price, signal_date, fill_date, reason="divergence_stoploss", exit_z=exit_z)
                    stopped.append((ticker_x,ticker_y))

        return stopped

    def rebalance(self, fill_price, hedge_ratios):
        """
        Rebalance the short leg such that the dollar value matches todays
        hedge ratio. Changes in position balance smaller than tolerance aren't touched such that
        fees and such don't eat up the positions profit.

        Parameters
        ----------
           fill_price : Pandas.Series
              Prices the adjustment is filled at
           hedge_ratios : Pandas.Series
              Hedge ratio of pairs at the signal date
        """
        min_hr, max_hr = self.settings.min_max_hedgeratio
        for pair, pos in self.positions.items():
            hedge_ratio = hedge_ratios[pair]
            if not min_hr <= hedge_ratio <= max_hr:
                continue
            beta = 1 / hedge_ratio if pos.entry_signal == 1 else hedge_ratio
            long_px = fill_price[pos.long_ticker]
            short_px = fill_price[pos.short_ticker]
            target_short = int(beta * pos.long_shares * long_px / short_px)
            delta_short = target_short - pos.short_shares
            qty = abs(delta_short)
            if delta_short == 0 or qty <= self.settings.rebalance_tolerance * target_short:
                continue

            fee = self.calc_comm(qty, short_px) + self.calc_cat(qty)
            if delta_short > 0:
                fee += self.calc_sell_fees(qty, short_px)
            spread = self.calc_spread_cost(0, long_px, qty, short_px)
            delta_cash = delta_short * short_px
            self.cash += delta_cash
            pos.buy_price -= delta_cash
            if self.pay_fees:
                self.cash -= fee
            if self.pay_spread:
                self.cash -= spread
            pos.entry_fee += fee
            pos.entry_spread += spread
            pos.short_shares = target_short

    def alpha_beta(self):
        daily_rf = (1 + self.risk_free_rates) ** (1 / 252) - 1
        curves = {"": self.equity_curve.pct_change() - (daily_rf if self.accrue_interest else 0.0)}
        if self.accrue_interest:
            curves[" no interest"] = self.strategy_return_curve
        ticker_width = max(len(t + suffix) for t in self.benchmark_prices.columns for suffix in curves)
        for ticker in self.benchmark_prices.columns:
            bench_ret = self.benchmark_prices[ticker].pct_change() - daily_rf
            for suffix, port_ret in curves.items():
                temp_data = pd.concat([port_ret, bench_ret], axis=1, keys=["port", "bench"]).dropna()
                size = len(temp_data)
                lags = int(4 * (size / 100) ** (2 / 9)) # Newey & Wests standard general rule
                # We use HAC as we expect periods of different volitility to produce uneven residuals -> Heteroskedasticity
                fit = OLS(temp_data["port"], add_constant(temp_data["bench"])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
                print(f'{ticker+suffix:<{ticker_width}}: alpha: {252 * fit.params["const"]: .5f} alpha_t: {fit.tvalues["const"]: .5f} beta: {fit.params["bench"]: .5f} beta_t: {fit.tvalues["bench"]: .5f} r2: {fit.rsquared: .5f} n: {size}')

    def plot(self):
        fig, ax = plt.subplots()
        ax.set_title("Equity curve")
        ax.minorticks_on()
        ax.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
        ax.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
        ax.plot(self.equity_no_int_curve, label = "Strategy")
        ax.axhline(y=self.settings.initial_capital, color='r')
        ax.legend()
        plt.show()
        plt.close(fig)

        daily_risk_free = (1 + self.risk_free_rates) ** (1 / 252) - 1
        rf_curve = self.initial_capital * (1 + daily_risk_free.shift(1, fill_value=0)).cumprod()
        fig, ax = plt.subplots()
        ax.set_title("Equity curve")
        ax.minorticks_on()
        ax.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
        ax.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
        ax.plot(self.equity_curve, label = "Strategy")
        ax.plot(rf_curve, label = "Risk free rate")
        ax.legend()
        plt.show()
        plt.close(fig)
