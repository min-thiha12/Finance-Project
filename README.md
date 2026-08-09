# AAPL Direction Prediction: Random Forest vs Buy & Hold

Does a machine learning model, using basic technical indicators, actually beat doing nothing?

## The Question

Can a Random Forest classifier — using simple technical indicators (returns, volatility, moving averages) — predict AAPL's future price direction well enough to beat a plain buy-and-hold strategy? And does the answer change depending on *how* the prediction is framed (1-day vs 5-day) and *how* it's turned into a trading rule (re-checking daily vs holding a position)?

## Data & Method

- **Source**: Daily OHLCV price data for AAPL, 2015–2024, via `yfinance`.
- **Features**: `returns` (daily % change), `volatility` (20-day rolling std of returns), `ma_20` and `ma_60` (20-day and 60-day moving averages of price).
- **Deliberately excluded**: the raw closing price itself. Including it risked the model learning a spurious pattern — AAPL's price simply trended from ~$24 (2015) to ~$253 (2024), and a model could latch onto "price is a big number" as a fake predictor of direction, rather than learning anything about genuine momentum or risk.
- **Train/test split**: chronological, not random — trained on 2015–2021, tested on 2022–2024. A random split would leak future information into training (a form of look-ahead bias): the model could effectively "see" data from after a test date during training, which could never happen in real trading.
- **Model**: `RandomForestClassifier` (scikit-learn), default parameters, `random_state=42`.

A note on a bug caught and fixed during development: an early version of the target label used `(future_price > current_price).astype(int)`, which silently converts missing values (`NaN`, for rows with no future price yet) into a fake `0` rather than leaving them missing. This is a subtle but serious trap — it fabricates a label the model has no right to know. The fix was to explicitly preserve `NaN` for these rows and drop them before training, rather than let the comparison silently invent an answer.

## Three Model Variants Tested

1. **1-day target, daily trading** — predicts whether tomorrow's return will be positive; buys/sells based on that day's actual return.
2. **5-day target, daily re-check** — predicts whether price will be higher 5 trading days from now; re-evaluates this question fresh every day, but the backtest still only captures that single day's return.
3. **5-day target, full hold** — same 5-day prediction, but the backtest actually holds the position for the full 5-day window once triggered, checking in only every 5 days (non-overlapping).

## Results

| Model | Accuracy | Baseline* | Final Return | Buy & Hold Return |
|---|---|---|---|---|
| 1-day | 51.9% | 53.1% | 16.7% | 44.4% |
| 5-day (daily re-check) | 53.6% | 54.7% | 31.4% | 46.1% |
| 5-day (full hold) | — | — | **43.4%** | 42.7% |

*Baseline = accuracy from naively always predicting "up," reflecting how often the asset actually rose during the test period. A model must beat this to be adding real value.

**Note on the Buy & Hold column:** the three "Buy & Hold Return" figures differ slightly (44.4% / 46.1% / 42.7%) even though buy-and-hold is the same strategy in every row. This is because each model's target definition drops a different number of trailing rows during NaN cleaning — the 1-day target drops 1 row, the 5-day (daily re-check) target drops 5, and the 5-day (full hold) version only samples every 5th day — producing marginally different test-period date ranges (within a few days of each other at the edges). The differences are small enough not to change the conclusions, but the three rows are not measured over an identical set of dates.

## Key Findings

**Neither daily-reset model beat buy-and-hold.** Both the 1-day and 5-day (daily re-check) models underperformed simple buy-and-hold, and — importantly — the 5-day model's *higher* raw accuracy (53.6% vs 51.9%) did not represent a real improvement in skill. Its baseline was also higher (54.7% vs 53.1%), so the gap below baseline stayed almost identical for both. Raw accuracy alone is a misleading way to judge a model; it must always be read against the correct baseline for its own target.

**The full-hold model narrowly won — but not because it predicted better.** In fact, it had the *largest* missed-gain days and the *largest* false-positive losses of all three variants tested. Its edge came from an asymmetry in the trading mechanism itself: correctly predicting a bad 5-day stretch and staying out avoids the *entire* stretch of loss, while incorrectly predicting a good stretch and staying out costs the *entire* stretch of gain. Concretely:

- **2022 (a down year)**: the strategy lost far less than buy-and-hold (−12.95% vs −28.11%).
- **2023–2024 (a recovery)**: the strategy gained far less than buy-and-hold (+55.7% vs +73.5%).

These two effects largely offset, with the 2022 loss-avoidance turning out to be slightly larger — producing a narrow overall win. This is a dataset-specific coincidence of magnitudes, not evidence of consistent skill.

**A handful of extreme days drive a large share of the results.** AAPL's single biggest daily move in the test period (+7.26% on 2024-06-11) was missed by every model variant tested. Missing just a few outsized days accounts for a disproportionate share of underperformance — a well-documented risk of any market-timing strategy.

**Comparing "top 10 worst days" across models isn't fair without adjusting for sample size.** The full-hold model makes far fewer decisions (150, one every 5 days) than the daily models (~750). Its "top 10" therefore represents a much larger *proportion* of its total outcomes than the daily models' "top 10" does of theirs, making its extremes look more dramatic partly as an artifact of sample size, not just the trading mechanism. Total-period returns, win rate, and max drawdown are fairer, proportion-based comparisons.

## Limitations

- **Single stock only** (AAPL) — none of these findings are shown to generalize to other stocks or market regimes.
- **No transaction costs or slippage modelled** — a real implementation would face costs that could erode the full-hold model's already-narrow edge.
- **One train/test split, not cross-validated** — the full-hold model's win rests on a single specific 3-year window; a different split could easily reverse it.
- **Max drawdown was nearly identical** between the winning strategy and buy-and-hold (−27.4% vs −26.6%) — the full-hold model's advantage is a *return* story, not a *risk-reduction* story, despite outperforming during the 2022 downturn.

## What I'd Try Next

- Test the same three variants across multiple stocks and sectors to check whether the full-hold advantage generalizes or is AAPL/period-specific.
- Walk-forward validation across several train/test splits rather than a single fixed cutoff.
- Add features less tied to raw trend (e.g. RSI, volume-based signals) to see if they add genuine signal beyond what moving averages capture.
- Explicitly model transaction costs to test whether the full-hold model's edge survives real-world frictions.
