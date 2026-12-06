import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


STARTING_CASH = 10_000.0
POSITION_SIZE = 0.95
COMMISSION = 0.00

working_dir = Path(__file__).resolve().parent
trained_models_dir = working_dir / "trained_models"
metadata_path = trained_models_dir / "metadata.json"


def load_metadata():
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing metadata file: {metadata_path}\n"
            "Run main-v6.py first so it can train and save the model artifacts."
        )

    return json.loads(metadata_path.read_text())


def build_labels(df, forward_days, buy_threshold, sell_threshold):
    future_return = df["target_stock_close"].shift(-forward_days) / df["target_stock_close"] - 1

    df = df.copy()
    df["target_label"] = 0
    df.loc[future_return >= buy_threshold, "target_label"] = 1
    df.loc[future_return <= sell_threshold, "target_label"] = -1
    df = df.loc[future_return.notna()].copy()

    return df


def backtest_model(model_name, pipeline, df, feature_columns):
    backtest_df = df.copy()
    X = backtest_df[feature_columns]

    backtest_df["signal"] = pipeline.predict(X)

    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X)
        proba_df = pd.DataFrame(proba, index=X.index, columns=pipeline.classes_)
        backtest_df["confidence"] = proba_df.max(axis=1)
        backtest_df["buy_probability"] = proba_df.get(1, pd.Series(0.0, index=X.index))
        backtest_df["sell_probability"] = proba_df.get(-1, pd.Series(0.0, index=X.index))
    else:
        backtest_df["confidence"] = np.nan
        backtest_df["buy_probability"] = np.nan
        backtest_df["sell_probability"] = np.nan

    cash = STARTING_CASH
    shares = 0
    entry_price = 0.0
    portfolio_val = []
    trade_log = []

    for date, row in backtest_df.iterrows():
        price = row["target_stock_close"]
        signal = row["signal"]
        conf = row["confidence"]

        current_value = cash + shares * price
        portfolio_val.append({"date": date, "portfolio_value": current_value})

        if signal == 1 and shares == 0 and cash > 0:
            spend = cash * POSITION_SIZE
            shares_bought = int(spend // price)

            if shares_bought > 0:
                cost = shares_bought * price + COMMISSION
                cash -= cost
                shares = shares_bought
                entry_price = price

                trade_log.append({
                    "date": date,
                    "model": model_name,
                    "action": "BUY",
                    "price": price,
                    "shares": shares_bought,
                    "value": cost,
                    "confidence": None if pd.isna(conf) else round(conf, 4),
                    "cash_after": round(cash, 2),
                    "pnl": None,
                    "pnl_pct": None,
                })

        elif signal == -1 and shares > 0:
            proceeds = shares * price - COMMISSION
            pnl = proceeds - (shares * entry_price)
            pnl_pct = (price - entry_price) / entry_price

            trade_log.append({
                "date": date,
                "model": model_name,
                "action": "SELL",
                "price": price,
                "shares": shares,
                "value": proceeds,
                "confidence": None if pd.isna(conf) else round(conf, 4),
                "cash_after": round(cash + proceeds, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct * 100, 2),
            })

            cash += proceeds
            shares = 0
            entry_price = 0.0

    if shares > 0:
        final_price = backtest_df["target_stock_close"].iloc[-1]
        proceeds = shares * final_price - COMMISSION
        pnl = proceeds - (shares * entry_price)
        pnl_pct = (final_price - entry_price) / entry_price

        trade_log.append({
            "date": backtest_df.index[-1],
            "model": model_name,
            "action": "SELL (end)",
            "price": final_price,
            "shares": shares,
            "value": proceeds,
            "confidence": None,
            "cash_after": round(cash + proceeds, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct * 100, 2),
        })

        cash += proceeds
        shares = 0

    portfolio_df = pd.DataFrame(portfolio_val).set_index("date")
    trades_df = pd.DataFrame(trade_log)

    start_price = backtest_df["target_stock_close"].iloc[0]
    end_price = backtest_df["target_stock_close"].iloc[-1]
    buy_hold_return = (end_price - start_price) / start_price
    final_value = cash
    total_return = (final_value - STARTING_CASH) / STARTING_CASH

    portfolio_returns = portfolio_df["portfolio_value"].pct_change().dropna()
    if portfolio_returns.std() and not np.isclose(portfolio_returns.std(), 0.0):
        sharpe_ratio = np.sqrt(252) * portfolio_returns.mean() / portfolio_returns.std()
    else:
        sharpe_ratio = np.nan

    running_max = portfolio_df["portfolio_value"].cummax()
    drawdown = portfolio_df["portfolio_value"] / running_max - 1
    max_drawdown = drawdown.min()

    closed_trades = trades_df[trades_df["action"].str.startswith("SELL")].copy() if not trades_df.empty else pd.DataFrame()
    wins = int((closed_trades["pnl"] > 0).sum()) if not closed_trades.empty else 0
    losses = int((closed_trades["pnl"] <= 0).sum()) if not closed_trades.empty else 0
    avg_win = closed_trades.loc[closed_trades["pnl_pct"] > 0, "pnl_pct"].mean() if not closed_trades.empty else np.nan
    avg_loss = closed_trades.loc[closed_trades["pnl_pct"] <= 0, "pnl_pct"].mean() if not closed_trades.empty else np.nan
    best_trade = closed_trades["pnl_pct"].max() if not closed_trades.empty else np.nan
    worst_trade = closed_trades["pnl_pct"].min() if not closed_trades.empty else np.nan
    win_rate = wins / len(closed_trades) if len(closed_trades) else 0.0

    return {
        "model": model_name,
        "period_start": backtest_df.index.min().date(),
        "period_end": backtest_df.index.max().date(),
        "starting_capital": STARTING_CASH,
        "final_value": final_value,
        "strategy_return_pct": total_return * 100,
        "buy_hold_return_pct": buy_hold_return * 100,
        "alpha_pct": (total_return - buy_hold_return) * 100,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown * 100,
        "total_trades": len(closed_trades),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate * 100,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "best_trade_pct": best_trade,
        "worst_trade_pct": worst_trade,
        "portfolio_df": portfolio_df,
        "trades_df": trades_df,
    }


def print_summary(result):
    print("=" * 55)
    print(f"  BACKTEST RESULTS: {result['model']}")
    print("=" * 55)
    print(f"  Period:            {result['period_start']} → {result['period_end']}")
    print(f"  Starting capital:  ${result['starting_capital']:,.2f}")
    print(f"  Final value:       ${result['final_value']:,.2f}")
    print()
    print(f"  Strategy return:   {result['strategy_return_pct']:+.2f}%")
    print(f"  Buy & hold return: {result['buy_hold_return_pct']:+.2f}%")
    print(f"  Alpha (vs B&H):    {result['alpha_pct']:+.2f}%")
    print()
    print(f"  Sharpe ratio:      {result['sharpe_ratio']:.2f}" if not pd.isna(result["sharpe_ratio"]) else "  Sharpe ratio:      N/A")
    print(f"  Max drawdown:      {result['max_drawdown_pct']:+.2f}%")
    print()
    print(f"  Total trades:      {result['total_trades']}")
    print(f"  Wins:              {result['wins']}")
    print(f"  Losses:            {result['losses']}")
    print(f"  Win rate:          {result['win_rate_pct']:.1f}%")
    print(f"  Avg win:           {result['avg_win_pct']:+.2f}%" if not pd.isna(result["avg_win_pct"]) else "  Avg win:           N/A")
    print(f"  Avg loss:          {result['avg_loss_pct']:+.2f}%" if not pd.isna(result["avg_loss_pct"]) else "  Avg loss:          N/A")
    print(f"  Best trade:        {result['best_trade_pct']:+.2f}%" if not pd.isna(result["best_trade_pct"]) else "  Best trade:        N/A")
    print(f"  Worst trade:       {result['worst_trade_pct']:+.2f}%" if not pd.isna(result["worst_trade_pct"]) else "  Worst trade:       N/A")
    print("=" * 55)


def main():
    metadata = load_metadata()

    data_path = working_dir / metadata["training_data_file_name"]
    data = pd.read_csv(data_path, parse_dates=["Date"], index_col="Date")
    data = build_labels(
        data,
        metadata["forward_days"],
        metadata["buy_threshold"],
        metadata["sell_threshold"],
    )

    feature_columns = metadata["feature_columns"]
    missing_columns = [col for col in feature_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "The saved model expects feature columns that are missing from the CSV: "
            + ", ".join(missing_columns)
        )

    model_paths = sorted(trained_models_dir.glob("*.joblib"))
    if not model_paths:
        raise FileNotFoundError(
            f"No saved model files found in {trained_models_dir}.\n"
            "Run main-v6.py first so it can train and save the models."
        )

    summary_rows = []
    for model_path in model_paths:
        model_name = model_path.stem
        pipeline = joblib.load(model_path)
        result = backtest_model(model_name, pipeline, data, feature_columns)
        print_summary(result)

        trades_path = trained_models_dir / f"{model_name}_trades.csv"
        result["trades_df"].to_csv(trades_path, index=False)

        summary_rows.append({
            "model": model_name,
            "strategy_return_pct": round(result["strategy_return_pct"], 2),
            "buy_hold_return_pct": round(result["buy_hold_return_pct"], 2),
            "alpha_pct": round(result["alpha_pct"], 2),
            "sharpe_ratio": None if pd.isna(result["sharpe_ratio"]) else round(result["sharpe_ratio"], 2),
            "max_drawdown_pct": round(result["max_drawdown_pct"], 2),
            "total_trades": result["total_trades"],
            "win_rate_pct": round(result["win_rate_pct"], 1),
            "final_value": round(result["final_value"], 2),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("strategy_return_pct", ascending=False)
    summary_path = trained_models_dir / "backtester_v2_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nModel Summary")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
