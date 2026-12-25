# Making a portfolio backtest about 7 times faster, after finding the real bottleneck

Compares two portfolio strategies (highest Sharpe ratio, and lowest expected tail loss) over 1,080 settings, 12 ETFs and 2,582 trading days. The hard part was making a search of that size fast and reliable.

**Main finding:** the optimizer was not the slow part. Profiling showed that 80 to 90% of the time went to preparing data in pandas.

| Step | Before | After | Gain |
|---|---|---|---|
| One backtest, highest Sharpe | 2.59 s | 0.49 s | 5.3× |
| One backtest, lowest tail loss | 3.07 s | 1.03 s | 3.0× |
| Full search of 1,080 settings | about 51.5 min | about 7.4 min | 7.0× |

The first two gains come from replacing pandas with NumPy arrays. The third comes from running the search in parallel with MPI (1 coordinator and 7 workers, 99.3% efficiency). The 51.5 minutes is the implied time for running the same tasks one at a time.

## Reliability

The first version used a general-purpose solver (SLSQP), which failed to reach a clean optimum on about 79% of rebalance dates for the tail-loss strategy. Rewriting both problems in convex form (Charnes-Cooper and Rockafellar-Uryasev) and solving them with Clarabel reached the optimum on every date.

## The honest result

After trading costs, a simple 60/40 stock and bond portfolio beat both strategies on risk-adjusted return. A faster, more reliable optimizer did not make a better investment. High turnover was the main reason for the Sharpe strategy.

![Best Sharpe ratio by trading cost](outputs/notebook2_sharpe_decay_by_cost.png)

## Run it

```bash
pip install numpy pandas scikit-learn cvxpy clarabel mpi4py yfinance
python data/build_etf_returns.py          # downloads prices, writes data/returns.csv
mpiexec -n 8 python mpi_grid_search.py    # 1 coordinator + 7 workers
```

New price downloads can change the numbers slightly.

## Where to look

- [`reports/final_report.pdf`](reports/final_report.pdf): the full write-up
- [`01_Methodology_Validation.ipynb`](01_Methodology_Validation.ipynb): old solver against convex form
- [`02_Optimized_Strategy_Comparison.ipynb`](02_Optimized_Strategy_Comparison.ipynb): results against 60/40
- [`mpi_grid_search.py`](mpi_grid_search.py): the parallel search

## Team

David Lee, Yoonseol Winter Jang and Donggyu Kim. NYU DS-GA 1019 Advanced Python, Spring 2026.
