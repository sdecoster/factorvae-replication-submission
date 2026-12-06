"""Experiment 3 (Table 3, Figure 6): Qlib-convention TopK-Drop backtest on the dated CSI 300 universe.

The paper defers the strategy to Qlib's TopkDropoutStrategy (footnote 2) and its
"strict backtest" to Qlib's default exchange. This module re-implements those rules
without depending on Qlib, so every assumption is visible here:

* Timing. A score dated forecast day t is used to trade at the close of session t+1;
  the position then earns close(t+1) -> close(t+2), which is exactly the training
  label `forward_return`. Nothing dated t is traded on day t.
* Universe. Candidates are the stocks flagged `in_csi300` on the forecast day
  (the handoff's dated membership), scored by the model that day.
* TopK-Drop (k=50, n_drop=5). Holdings are ranked by today's score; a holding is
  sold only if it falls into the bottom n_drop of (holdings + the best new
  candidates); the freed cash plus idle cash is split equally over the top-ranked
  non-held candidates. Existing positions are NOT rebalanced, so weights drift.
* Tradability. A stock with no bar on the trade session (suspension / vendor gap)
  cannot be traded either way. |change| >= limit_threshold (default 9.5%) blocks
  buys at limit-up and sells at limit-down. Blocked sells stay held. (Qlib's strategy
  default additionally forbids both directions at either limit; exposure here is <1%.)
* Costs. Qlib benchmark-config settings: 5 bps on buys, 15 bps on sells, minimum 5 CNY per trade.
  Orders are rounded down to 100-share lots at the adjusted close, and buys deploy
  95% of cash (Qlib's default risk_degree), so a small cash buffer is always idle.
* Metrics. Table 3 convention is Qlib's `risk_analysis` on daily excess return
  (portfolio return - benchmark return - cost): annualized return = mean x 238,
  information ratio = mean / std x sqrt(238), max drawdown on the cumulative SUM.
  A compounded, course-style set (CAGR, Sharpe at 252, Sortino, Calmar, turnover)
  is reported alongside for readers who prefer it; the two are not interchangeable.
"""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

TRADING_DAYS_QLIB = 238
TRADING_DAYS = 252


@dataclass
class BacktestConfig:
    topk: int = 50
    n_drop: int = 5
    account: float = 1e8
    open_cost: float = 0.0005
    close_cost: float = 0.0015
    min_cost: float = 5.0
    limit_threshold: float = 0.095
    trade_unit: int = 100
    risk_degree: float = 0.95   # Qlib BaseSignalStrategy default: share of cash deployed in buys
    risk_aversion: float = 0.0  # eta in mu - eta * sigma; 0 reproduces TopK-Drop on mu


@dataclass
class Market:
    """Session-indexed price panel for the trade window; built once from the handoff bars."""
    sessions: np.ndarray          # sorted session ids covered by the panel
    instruments: pd.Index
    close: np.ndarray             # [S, N] adjusted close, NaN when no bar
    change: np.ndarray            # [S, N] daily change, NaN when no bar
    factor: np.ndarray            # [S, N] adjustment factor, NaN when no bar
    benchmark: pd.Series          # benchmark close indexed by session id

    @classmethod
    def from_handoff(cls, bars, sessions, first_session, last_session):
        window = bars[(bars.session_id >= first_session) & (bars.session_id <= last_session)]
        close = window.pivot(index='session_id', columns='instrument', values='close')
        full = np.arange(first_session, last_session + 1)
        close = close.reindex(full)
        change = window.pivot(index='session_id', columns='instrument', values='change').reindex(full, columns=close.columns)
        factor = window.pivot(index='session_id', columns='instrument', values='factor').reindex(full, columns=close.columns)
        benchmark = sessions.set_index('session_id')['close'].reindex(full)
        if benchmark.isna().any():
            raise ValueError('Benchmark close missing inside the trade window')
        return cls(full, close.columns, close.to_numpy(float), change.to_numpy(float), factor.to_numpy(float), benchmark)

    def row(self, session):
        return int(session - self.sessions[0])


def select_orders(score, held, topk, n_drop):
    """Qlib TopkDropoutStrategy (method_sell='bottom', method_buy='top').

    score: Series over today's candidate universe (held names may be missing -> NaN).
    held: list of currently held instruments. Returns (sell, buy) in rank order.
    """
    last = score.reindex(held).sort_values(ascending=False).index
    candidates = score[~score.index.isin(last)].dropna().sort_values(ascending=False).index
    today = candidates[: max(n_drop + topk - len(last), 0)]
    comb = score.reindex(last.union(today, sort=False)).sort_values(ascending=False).index
    sell = last[last.isin(comb[-n_drop:])] if n_drop > 0 and len(comb) else last[:0]
    buy = today[: len(sell) + topk - len(last)]
    return list(sell), list(buy)


def run_backtest(scores, market, config=BacktestConfig()):
    """scores: DataFrame [instrument, session_id, score] where session_id is the forecast day t.

    Returns (daily DataFrame indexed by P&L session, positions DataFrame).
    """
    if config.topk < 1 or config.n_drop < 0 or config.n_drop > config.topk:
        raise ValueError('topk must be positive and 0 <= n_drop <= topk')
    by_day = {s: g.set_index('instrument')['score'] for s, g in scores.groupby('session_id')}
    forecast_days = sorted(by_day)
    cash, shares = config.account, {}
    last_value = config.account
    rows, positions = [], []
    for t in forecast_days:
        trade = t + 1
        if trade + 1 > market.sessions[-1]:
            break
        r = market.row(trade)
        score = by_day[t]
        score = score[score.index.isin(market.instruments)]
        sell, buy = select_orders(score, list(shares), config.topk, config.n_drop)
        col = {inst: i for i, inst in enumerate(market.instruments)}
        close, change = market.close[r], market.change[r]
        cost_today, sold_value, bought_value = 0.0, 0.0, 0.0
        for inst in sell:
            c = col[inst]
            if not np.isfinite(close[c]) or change[c] <= -config.limit_threshold:
                continue  # suspended or limit-down: cannot sell, stays held
            value = shares.pop(inst) * close[c]
            cost = max(value * config.close_cost, config.min_cost)
            cash += value - cost
            cost_today += cost
            sold_value += value
        tradable_buy = [i for i in buy if np.isfinite(close[col[i]]) and change[col[i]] < config.limit_threshold]
        if tradable_buy:
            budget = cash * config.risk_degree / len(buy)  # Qlib splits over the planned list, not the tradable subset
            for inst in tradable_buy:
                c = col[inst]
                affordable = min(budget, cash / (1 + config.open_cost))  # Qlib shrinks a buy that exceeds cash
                amount = np.floor(affordable / (close[c] * config.trade_unit)) * config.trade_unit
                if amount <= 0:
                    continue
                value = amount * close[c]
                cost = max(value * config.open_cost, config.min_cost)
                if value + cost > cash:
                    continue
                shares[inst] = shares.get(inst, 0) + amount
                cash -= value + cost
                cost_today += cost
                bought_value += value
        # mark to market at the close of trade+1 (the P&L day of this forecast)
        p = r + 1
        pos_value = 0.0
        for inst, amount in shares.items():
            c = col[inst]
            price = market.close[p, c]
            if not np.isfinite(price):
                price = _last_price(market, p, c)
            pos_value += amount * price
        value = cash + pos_value
        gross_return = (value + cost_today - last_value) / last_value
        bench = market.benchmark.iloc[p] / market.benchmark.iloc[p - 1] - 1
        rows.append({'forecast_session': t, 'trade_session': trade, 'session_id': int(market.sessions[p]),
                     'return': gross_return, 'cost': cost_today / last_value, 'bench': bench,
                     'turnover': (sold_value + bought_value) / 2 / last_value,  # one-sided
                     'holdings': len(shares),
                     'sold': len(sell), 'bought': len(tradable_buy), 'value': value})
        positions.append(pd.DataFrame({'trade_session': trade, 'instrument': list(shares), 'shares': list(shares.values())}))
        last_value = value
    daily = pd.DataFrame(rows).set_index('session_id')
    daily['excess_with_cost'] = daily['return'] - daily['bench'] - daily['cost']
    daily['excess_without_cost'] = daily['return'] - daily['bench']
    daily['return_with_cost'] = daily['return'] - daily['cost']
    return daily, pd.concat(positions, ignore_index=True) if positions else pd.DataFrame()


def _last_price(market, p, c):
    col = market.close[:p + 1, c]
    finite = col[np.isfinite(col)]
    if len(finite) == 0:
        raise ValueError('Held instrument has no price history')
    return finite[-1]


def risk_analysis(r, periods=TRADING_DAYS_QLIB):
    """Qlib `risk_analysis` (mode='sum'): the convention behind the paper's AR / SR / MDD."""
    r = pd.Series(r).dropna()
    mean, std = r.mean(), r.std(ddof=1)
    cum = r.cumsum()
    return {'mean': float(mean), 'std': float(std), 'annualized_return': float(mean * periods),
            'information_ratio': float(mean / std * np.sqrt(periods)) if std > 0 else float('nan'),
            'max_drawdown': float((cum - cum.cummax()).min()), 'days': int(len(r))}


def compounded_metrics(r, turnover=None, periods=TRADING_DAYS):
    """Course-style metrics on a compounded equity curve (not the paper's convention)."""
    r = pd.Series(r).dropna()
    equity = (1 + r).cumprod()
    years = len(r) / periods
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else float('nan')
    vol = float(r.std(ddof=1) * np.sqrt(periods))
    downside = r[r < 0].std(ddof=1) * np.sqrt(periods)
    mdd = float((equity / equity.cummax() - 1).min())
    out = {'total_return': float(equity.iloc[-1] - 1), 'cagr': cagr, 'annual_vol': vol,
           'sharpe': float(r.mean() / r.std(ddof=1) * np.sqrt(periods)) if r.std(ddof=1) > 0 else float('nan'),
           'sortino': float(r.mean() * periods / downside) if downside > 0 else float('nan'),
           'max_drawdown': mdd, 'calmar': float(cagr / -mdd) if mdd < 0 else float('nan'),
           'win_rate': float((r > 0).mean())}
    if turnover is not None:
        out['avg_daily_turnover'] = float(pd.Series(turnover).mean())
    return out


def summarize(daily):
    return {'table3_qlib_convention': {
                'excess_return_with_cost': risk_analysis(daily['excess_with_cost']),
                'excess_return_without_cost': risk_analysis(daily['excess_without_cost']),
                'return_with_cost': risk_analysis(daily['return_with_cost']),
                'benchmark': risk_analysis(daily['bench'])},
            'compounded_course_convention': {
                'portfolio_with_cost': compounded_metrics(daily['return_with_cost'], daily['turnover']),
                'benchmark': compounded_metrics(daily['bench'])},
            'first_pnl_session': int(daily.index[0]), 'last_pnl_session': int(daily.index[-1]),
            'avg_holdings': float(daily['holdings'].mean()), 'total_cost': float(daily['cost'].sum())}


PAPER_TABLE3 = {'FactorVAE': {'annualized_return': 0.1532, 'information_ratio': 1.92, 'max_drawdown': -0.0447},
                'FactorVAE(TDrisk)': {'annualized_return': 0.1632, 'information_ratio': 2.09, 'max_drawdown': -0.0450},
                'CA': {'annualized_return': 0.0362, 'information_ratio': 0.47, 'max_drawdown': -0.0700},
                'Linear': {'annualized_return': 0.0001, 'information_ratio': 0.02, 'max_drawdown': -0.0802}}


def config_dict(config):
    return asdict(config)
