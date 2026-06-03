from mpi4py import MPI
import json
import time
from itertools import product
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


OUTPUTS_DIR = Path('outputs')
OUTPUTS_DIR.mkdir(exist_ok=True)
SHARPE_EPS = 1e-10
WEIGHT_EPS = 1e-10
SIGMA_REG_EPS = 1e-6


def clipped_weights(weights, max_weight):
    w = np.asarray(weights, dtype=float).copy()
    n = len(w)
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError(f'max_weight={max_weight} is infeasible for {n} assets')

    w = np.clip(w, 0.0, None)
    w[w < WEIGHT_EPS] = 0.0
    total = float(w.sum())
    if total < WEIGHT_EPS:
        return np.ones_like(w) / n

    w /= total
    capped = np.zeros(n, dtype=bool)
    for _ in range(n):
        over_cap = w > max_weight + 1e-12
        new_caps = over_cap & ~capped
        if not new_caps.any():
            break
        capped |= new_caps
        w[capped] = max_weight
        remaining = 1.0 - float(w[capped].sum())
        if remaining <= WEIGHT_EPS:
            w[~capped] = 0.0
            break
        uncapped = ~capped
        uncapped_total = float(w[uncapped].sum())
        if uncapped_total < WEIGHT_EPS:
            w[uncapped] = remaining / int(uncapped.sum())
        else:
            w[uncapped] = w[uncapped] / uncapped_total * remaining
    return w / float(w.sum())


def run_backtest_max_sharpe(returns_df, config):
    returns_array = returns_df.to_numpy(dtype=float)
    dates = returns_df.index
    columns = returns_df.columns
    n_assets = returns_array.shape[1]
    training_window = int(config['training_window'])
    rebalance_step = int(config['rebalance_step'])
    cost = float(config['cost'])
    max_weight = float(config['max_weight'])
    ewma_lambda = float(config['ewma_lambda'])
    rf = float(config.get('rf', 0.0))
    weights = np.ones(n_assets, dtype=float) / n_assets
    portfolio_values = [1.0]
    value_dates = [dates[training_window - 1]]
    weight_records = []
    rebalance_records = []
    eye = np.eye(n_assets)

    for t in range(training_window, len(dates), rebalance_step):
        rebalance_date = dates[t]
        window = returns_array[t - training_window:t]
        window = window[~np.isnan(window).any(axis=1)]

        periods = window.shape[0]
        ew = ewma_lambda ** np.arange(periods - 1, -1, -1, dtype=float)
        ew_sum = float(ew.sum())
        mu = (ew @ window) / ew_sum
        centered = window - mu
        sigma = (centered.T * ew) @ centered / ew_sum

        lw = LedoitWolf()
        lw.fit(window)
        delta = float(lw.shrinkage_)
        sigma_lw = (1.0 - delta) * sigma + delta * float(np.diag(sigma).mean()) * eye
        sigma_eval = (sigma_lw + sigma_lw.T) / 2.0 + SIGMA_REG_EPS * eye

        excess = mu - rf
        if np.all(excess <= 0.0):
            new_weights = np.ones(n_assets, dtype=float) / n_assets
        else:
            y = cp.Variable(n_assets, nonneg=True)
            kappa = cp.Variable(nonneg=True)
            problem = cp.Problem(
                cp.Minimize(cp.quad_form(y, sigma_eval)),
                [
                    excess @ y == 1,
                    cp.sum(y) == kappa,
                    y <= max_weight * kappa,
                    kappa >= 1e-6,
                ],
            )
            problem.solve(solver=cp.CLARABEL, verbose=False)
            if problem.status not in ('optimal', 'optimal_inaccurate') or y.value is None or kappa.value is None:
                new_weights = np.ones(n_assets, dtype=float) / n_assets
            else:
                new_weights = clipped_weights(np.asarray(y.value, dtype=float) / float(kappa.value), max_weight)

        vol = float(np.sqrt(max(new_weights @ sigma_eval @ new_weights, SHARPE_EPS)))
        objective_value = float(new_weights @ excess) / vol
        turnover_value = float(np.abs(new_weights - weights).sum())
        transaction_cost = cost * turnover_value
        weights = new_weights.copy()
        weight_records.append({'date': rebalance_date, **dict(zip(columns, weights))})
        rebalance_records.append({'date': rebalance_date, 'objective_value': objective_value, 'turnover': turnover_value})

        end_t = min(t + rebalance_step, len(dates))
        current_value = portfolio_values[-1]
        for day in range(t, end_t):
            period_return = float(returns_array[day] @ weights)
            if day == t:
                period_return -= transaction_cost
            current_value *= (1.0 + period_return)
            portfolio_values.append(current_value)
            value_dates.append(dates[day])

    weights_df = pd.DataFrame(weight_records).set_index('date') if weight_records else pd.DataFrame(columns=columns)
    rebalance_df = pd.DataFrame(rebalance_records).set_index('date') if rebalance_records else pd.DataFrame(columns=['objective_value', 'turnover'])
    pv = pd.Series(portfolio_values, index=value_dates)
    return {'pv': pv, 'daily_returns': pv.pct_change().dropna(), 'weights_df': weights_df, 'rebalance_df': rebalance_df}


def run_backtest_cvar(returns_df, config):
    returns_array = returns_df.to_numpy(dtype=float)
    dates = returns_df.index
    columns = returns_df.columns
    n_assets = returns_array.shape[1]
    training_window = int(config['training_window'])
    rebalance_step = int(config['rebalance_step'])
    cost = float(config['cost'])
    max_weight = float(config['max_weight'])
    cvar_alpha = float(config['cvar_alpha'])
    weights = np.ones(n_assets, dtype=float) / n_assets
    portfolio_values = [1.0]
    value_dates = [dates[training_window - 1]]
    weight_records = []
    rebalance_records = []

    for t in range(training_window, len(dates), rebalance_step):
        rebalance_date = dates[t]
        window = returns_array[t - training_window:t]
        window = window[~np.isnan(window).any(axis=1)]

        scenarios = window.shape[0]
        coeff = 1.0 / ((1.0 - cvar_alpha) * scenarios)
        w = cp.Variable(n_assets, nonneg=True)
        alpha = cp.Variable()
        z = cp.Variable(scenarios, nonneg=True)
        problem = cp.Problem(
            cp.Minimize(alpha + coeff * cp.sum(z)),
            [cp.sum(w) == 1, w <= max_weight, z >= -window @ w - alpha],
        )
        problem.solve(solver=cp.CLARABEL, verbose=False)
        if problem.status not in ('optimal', 'optimal_inaccurate') or w.value is None:
            new_weights = np.ones(n_assets, dtype=float) / n_assets
        else:
            new_weights = clipped_weights(np.asarray(w.value, dtype=float), max_weight)

        losses = -(window @ new_weights)
        alpha_q = float(np.quantile(losses, cvar_alpha))
        tail = losses[losses >= alpha_q]
        objective_value = float(tail.mean()) if len(tail) else alpha_q
        turnover_value = float(np.abs(new_weights - weights).sum())
        transaction_cost = cost * turnover_value
        weights = new_weights.copy()
        weight_records.append({'date': rebalance_date, **dict(zip(columns, weights))})
        rebalance_records.append({'date': rebalance_date, 'objective_value': objective_value, 'turnover': turnover_value})

        end_t = min(t + rebalance_step, len(dates))
        current_value = portfolio_values[-1]
        for day in range(t, end_t):
            period_return = float(returns_array[day] @ weights)
            if day == t:
                period_return -= transaction_cost
            current_value *= (1.0 + period_return)
            portfolio_values.append(current_value)
            value_dates.append(dates[day])

    weights_df = pd.DataFrame(weight_records).set_index('date') if weight_records else pd.DataFrame(columns=columns)
    rebalance_df = pd.DataFrame(rebalance_records).set_index('date') if rebalance_records else pd.DataFrame(columns=['objective_value', 'turnover'])
    pv = pd.Series(portfolio_values, index=value_dates)
    return {'pv': pv, 'daily_returns': pv.pct_change().dropna(), 'weights_df': weights_df, 'rebalance_df': rebalance_df}


def sharpe_ratio(returns_series, rf=0.0, periods_per_year=252):
    r = pd.Series(returns_series, dtype=float).dropna()
    if r.empty:
        return np.nan
    excess = r - rf / periods_per_year
    vol = float(excess.std(ddof=1) * np.sqrt(periods_per_year)) if len(excess) >= 2 else np.nan
    if pd.isna(vol) or vol < SHARPE_EPS:
        return np.nan
    return float(excess.mean() * periods_per_year / vol)


def total_return(returns_series):
    r = pd.Series(returns_series, dtype=float).dropna()
    return float((1.0 + r).prod() - 1.0) if not r.empty else np.nan


def max_drawdown(returns_series):
    r = pd.Series(returns_series, dtype=float).dropna()
    if r.empty:
        return np.nan
    wealth = (1.0 + r).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def cvar_95(returns_series):
    r = pd.Series(returns_series, dtype=float).dropna()
    if r.empty:
        return np.nan
    cutoff = r.quantile(0.05)
    tail = r[r <= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def return_to_cvar(returns_series):
    net_return = total_return(returns_series)
    tail_risk = abs(cvar_95(returns_series))
    if pd.isna(net_return) or pd.isna(tail_risk) or tail_risk < SHARPE_EPS:
        return np.nan
    return float(net_return / tail_risk)


def evaluate_task(returns_df, task):
    model = task['model']
    hist = run_backtest_max_sharpe(returns_df, task) if model == 'max_sharpe' else run_backtest_cvar(returns_df, task)
    daily_returns = hist['daily_returns']
    return {
        **task,
        'sharpe': sharpe_ratio(daily_returns, rf=float(task.get('rf', 0.0))),
        'total_return': total_return(daily_returns),
        'max_drawdown': max_drawdown(daily_returns),
        'cvar_95': cvar_95(daily_returns),
        'return_to_cvar': return_to_cvar(daily_returns),
    }


def build_tasks():
    costs = [0.000, 0.0005, 0.001, 0.002, 0.003]
    max_weights = [0.25, 0.40, 0.60]
    windows = [126, 252, 504]
    steps = [5, 21, 42]
    ewma_lambdas = [0.85, 0.90, 0.94, 0.97]
    cvar_alphas = [0.90, 0.95, 0.975, 0.99]
    tasks = []

    for cost, max_weight, training_window, rebalance_step, ewma_lambda in product(costs, max_weights, windows, steps, ewma_lambdas):
        tasks.append({
            'model': 'max_sharpe',
            'cost': cost,
            'max_weight': max_weight,
            'training_window': training_window,
            'rebalance_step': rebalance_step,
            'ewma_lambda': ewma_lambda,
            'cvar_alpha': 0.95,
        })

    for cost, max_weight, training_window, rebalance_step, cvar_alpha in product(costs, max_weights, windows, steps, cvar_alphas):
        tasks.append({
            'model': 'cvar',
            'cost': cost,
            'max_weight': max_weight,
            'training_window': training_window,
            'rebalance_step': rebalance_step,
            'ewma_lambda': 0.94,
            'cvar_alpha': cvar_alpha,
        })

    for task_id, task in enumerate(tasks):
        task['task_id'] = task_id
    return tasks


def timed_evaluate_task(returns_df, task):
    start = time.perf_counter()
    result = evaluate_task(returns_df, task)
    result['task_seconds'] = time.perf_counter() - start
    return result


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        returns = pd.read_csv('data/returns.csv', index_col=0, parse_dates=True).sort_index().fillna(0.0)
        returns_array = np.ascontiguousarray(returns.to_numpy(dtype=float))
        dates = returns.index.to_numpy()
        col_names = list(returns.columns)
        tasks = build_tasks()
        shape = returns_array.shape
    else:
        returns_array = None
        dates = None
        col_names = None
        tasks = None
        shape = None

    shape = comm.bcast(shape, root=0)
    dates = comm.bcast(dates, root=0)
    col_names = comm.bcast(col_names, root=0)
    tasks = comm.bcast(tasks, root=0)

    if rank != 0:
        returns_array = np.empty(shape, dtype=np.float64)
    comm.Bcast(returns_array, root=0)
    returns_df = pd.DataFrame(returns_array, index=pd.Index(dates), columns=col_names)

    local_compute_time = 0.0
    local_task_count = 0
    wall_time = 0.0

    if rank == 0:
        results = []
        start_wall = time.perf_counter()
        if size == 1:
            for task in tasks:
                result = timed_evaluate_task(returns_df, task)
                local_compute_time += result['task_seconds']
                local_task_count += 1
                results.append(result)
        else:
            task_iter = iter(tasks)
            for worker in range(1, size):
                try:
                    comm.send(next(task_iter), dest=worker, tag=1)
                except StopIteration:
                    comm.send(None, dest=worker, tag=0)

            finished = 0
            while finished < len(tasks):
                status = MPI.Status()
                worker_msg = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                worker_rank = status.Get_source()
                if worker_msg is not None:
                    results.append(worker_msg)
                    finished += 1
                try:
                    comm.send(next(task_iter), dest=worker_rank, tag=1)
                except StopIteration:
                    comm.send(None, dest=worker_rank, tag=0)
        wall_time = time.perf_counter() - start_wall
        pd.DataFrame(results).sort_values('task_id').to_csv(OUTPUTS_DIR / 'mpi_grid_results.csv', index=False)
    else:
        while True:
            task = comm.recv(source=0, tag=MPI.ANY_TAG)
            if task is None:
                break
            result = timed_evaluate_task(returns_df, task)
            local_compute_time += result['task_seconds']
            local_task_count += 1
            comm.send(result, dest=0, tag=1)

    local_stats = np.array([local_compute_time, local_task_count], dtype=np.float64)
    all_stats = None
    if rank == 0:
        all_stats = np.empty((size, 2), dtype=np.float64)
    comm.Gather(local_stats, all_stats, root=0)

    if rank == 0:
        worker_stats = all_stats if size == 1 else all_stats[1:]
        worker_times = worker_stats[:, 0]
        worker_counts = worker_stats[:, 1].astype(int)
        total_compute_time = float(worker_times.sum())
        worker_count = max(size - 1, 1)
        ideal_wall = total_compute_time / worker_count if worker_count else total_compute_time
        speedup = total_compute_time / wall_time if wall_time > 0 else np.nan
        efficiency = speedup / worker_count if worker_count else np.nan
        max_worker_time = float(worker_times.max()) if len(worker_times) else 0.0
        avg_worker_time = float(worker_times.mean()) if len(worker_times) else 0.0
        load_balance = avg_worker_time / max_worker_time if max_worker_time > 0 else np.nan
        timing = {
            'wall_time': float(wall_time),
            'ideal_wall': float(ideal_wall),
            'speedup': float(speedup),
            'efficiency': float(efficiency),
            'load_balance': float(load_balance),
            'total_compute_time': total_compute_time,
            'world_size': int(size),
            'worker_count': int(worker_count),
            'task_count': int(len(tasks)),
            'worker_compute_times': worker_times.tolist(),
            'worker_task_counts': worker_counts.tolist(),
        }
        with open(OUTPUTS_DIR / 'mpi_timing.json', 'w') as fh:
            json.dump(timing, fh, indent=2)
        print(json.dumps(timing, indent=2))


if __name__ == '__main__':
    main()
