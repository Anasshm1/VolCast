# VolCast

**Does an LSTM really forecast stock-market volatility better than simpler models?**

I compared three models on 26 years of S&P 500 data, with a strict time split and a statistical test. Short answer: no. A classic statistical model (GARCH) was the only one that reliably beat the simple baseline.

## Results

Forecast of the volatility of the next 5 trading days, on data the models never saw (2020 to 2026):

| Model | MAE | RMSE | Gain vs. baseline | Better than baseline? |
|---|---|---|---|---|
| Baseline (next week = last week) | 0.004497 | 0.006997 | | |
| **GARCH(1,1)** | **0.004139** | **0.006626** | **+7.9%** | **Yes** (p = 0.026) |
| LSTM (PyTorch), seed 42 | 0.004316 | 0.006880 | +4.0% | Not proven (p = 0.40) |

The LSTM changes a lot with the random seed, so one run proves nothing:

| Seed | LSTM gain vs. baseline | GARCH vs. LSTM |
|---|---|---|
| 42 | +4.0% | p = 0.25 |
| 1 | +6.9% | p = 0.77 |
| 2 | +2.5% | p = 0.20 |

**Conclusion:** GARCH has the lowest error in every run, but its lead over the LSTM is not statistically significant. Since it is also simpler, faster and gives the same answer every time, it is the one I would use.

## Two mistakes I fixed

The first version of this project claimed that GARCH beat the LSTM with p < 0.001. That was wrong:

1. **Data leak.** GARCH was fitted on the whole history, test period included. It is now fitted on the training period only. Its gain went from 8.2% to 7.9%.
2. **Overconfident test.** Two forecasts made a day apart share 4 of their 5 target days, so their errors are not independent. The Diebold-Mariano test now accounts for it, and the "p < 0.001" disappeared.

`tests/check_evaluation.py` checks both.

## Method

1. **Data:** S&P 500 daily closes, January 2000 to October 2026 (`yfinance`)
2. **Target:** standard deviation of the next 5 daily returns
3. **Split:** train 2000 to 2019, test 2020 to 2026 (COVID included), never shuffled
4. **Models:** baseline, GARCH(1,1), one-layer LSTM reading the last 20 returns
5. **Comparison:** same dates for every model, MAE, RMSE and Diebold-Mariano test

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py            # the results above
python run_pipeline.py 1          # another random seed for the LSTM
python tests/check_evaluation.py
```

## Limits

- The LSTM only sees past returns: no volume, no VIX, and no hyperparameter tuning. A richer one could do better.
- The test period mixes very different markets (COVID, 2022 inflation) in a single score.
- GARCH parameters stay fixed after 2019. Re-estimating them over time would be more realistic.

## Files

| File | Content |
|---|---|
| `run_pipeline.py` | Runs everything |
| `src/` | Data preparation, models, evaluation |
| `REPORT.md` | Detailed report, in French |
| `volcast.ipynb` | First exploration, in French. It still shows the old numbers, before the two fixes |

## License

MIT, see [LICENSE](LICENSE)
