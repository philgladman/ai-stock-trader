"""
Stock Price Prediction ML Pipeline v7
=====================================

This script trains multiple machine learning models to predict stock price movements
using technical indicators, macroeconomic data, and peer stock correlations.

Features:
- Multiple classifier algorithms (Logistic Regression, Decision Trees, Random Forest, etc.)
- Feature importance analysis (top 20 features per model)
- Comprehensive evaluation metrics
- Pipeline-based preprocessing
- Stock-specific optimizations

Target: Predict BUY/SELL/HOLD signals for AAPL stock based on 5-day forward returns
"""

#### NEXT STEPS:
## Remove 10 relevant stocks
import json
import time
from pathlib import Path
import joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report

# ML Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# Configuration
start_time             = time.perf_counter()
TEST_SIZE              = 0.20
MAX_ITER               = 1000
RANDOM_STATE           = 42
N_NEIGHBORS            = 5
STARTING_CASH          = 10_000
POSITION_SIZE          = 0.95
COMMISSION             = 0.00
TARGET_STOCK           = "AAPL"
FORWARD_DAYS           = 20    # Predict n days ahead
BUY_THRESHOLD          = 0.01  # > +n% return → BUY
SELL_THRESHOLD         = -0.005 # < -n% return → SELL
RUN_LABEL_SEARCH       = False # Set True to search label configs before training models
RUN_WALK_FORWARD       = True # Set True to run walk-forward validation after main training
WF_N_WINDOWS           = 5     # Number of walk-forward test windows
WF_MIN_TRAIN_PCT       = 0.60  # Minimum fraction of data used for the first training window
# FORWARD_DAYS_OPTIONS   = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20]
# BUY_THRESHOLD_OPTIONS  = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]
# SELL_THRESHOLD_OPTIONS = [-0.005, -0.01, -0.015, -0.02, -0.025, -0.03, -0.035, -0.04, -0.045, -0.05]
FORWARD_DAYS_OPTIONS   = [10]
BUY_THRESHOLD_OPTIONS  = [0.025]
SELL_THRESHOLD_OPTIONS = [-0.01]

# File paths
working_dir = Path(__file__).resolve().parent
training_data_file = working_dir / f"{TARGET_STOCK.lower()}_10y_1d_20_features_macro.csv"
trained_models_dir = working_dir / "trained_models"

def load_and_preprocess_data(file_path, forward_days=FORWARD_DAYS, buy_threshold=BUY_THRESHOLD, sell_threshold=SELL_THRESHOLD):
    """Load stock data and create target labels"""
    data = pd.read_csv(file_path, parse_dates=["Date"], index_col="Date")
    data = data.copy()  # Defragment DataFrame to avoid performance warnings

    # Create target: future return over next forward_days
    data["target_future_return"] = (
        data["target_stock_close"].shift(-forward_days) /
        data["target_stock_close"] - 1
    )

    # Remove rows without future data
    data = data[data["target_future_return"].notna()].copy()

    # Create classification labels
    def create_label(ret):
        if ret >= buy_threshold:
            return 1    # BUY
        elif ret <= sell_threshold:
            return -1   # SELL
        else:
            return 0    # HOLD

    data["target_label"] = data["target_future_return"].apply(create_label)
    data.drop(columns=["target_future_return", "target_stock_close"], inplace=True)

    return data


def evaluate_label_configuration(file_path, forward_days, buy_threshold, sell_threshold):
    """Evaluate one label configuration using a baseline model."""
    data = load_and_preprocess_data(
        file_path,
        forward_days=forward_days,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold
    )
    raw_prices = pd.read_csv(file_path, parse_dates=["Date"], index_col="Date")
    prices = raw_prices.loc[data.index, "target_stock_close"]

    X = data.drop('target_label', axis=1)
    y = data['target_label']

    numerical_cols = [col for col in X.columns if X[col].dtype in ['int64', 'float64']]
    categorical_cols = [col for col in X.columns if X[col].dtype == 'object']
    preprocessor = create_preprocessing_pipeline(numerical_cols, categorical_cols)

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', HistGradientBoostingClassifier(random_state=RANDOM_STATE))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = evaluate_model(y_test, y_pred, f"config_fd{forward_days}_b{buy_threshold}_s{sell_threshold}")

    bt = run_backtest(pd.Series(y_pred, index=X_test.index), prices.loc[X_test.index], forward_days)
    metrics.update({
        "forward_days":    forward_days,
        "buy_threshold":   buy_threshold,
        "sell_threshold":  sell_threshold,
        "signal_return%":  bt["signal"]["total_return_pct"],
        "time_return%":    bt["time"]["total_return_pct"],
        "buy_hold%":       bt["buy_hold_pct"],
        "signal_trades":   bt["signal"]["n_trades"],
        "time_trades":     bt["time"]["n_trades"],
        "signal_winrate%": bt["signal"]["win_rate"],
        "time_winrate%":   bt["time"]["win_rate"],
    })
    return metrics


def search_label_configurations(file_path, forward_days_options, buy_threshold_options, sell_threshold_options):
    """Loop through label config combinations in parallel and return ranked results."""
    combos = [
        (fd, bt, st)
        for fd in forward_days_options
        for bt in buy_threshold_options
        for st in sell_threshold_options
        if st < 0 and st < bt
    ]
    total = len(combos)
    width = len(str(total))

    def run_combo(i, fd, bt, st):
        print(f"Testing {i:0{width}d} of {total}: forward_days={fd}, buy={bt}, sell={st}")
        return evaluate_label_configuration(file_path, fd, bt, st)

    results = Parallel(n_jobs=-1)(
        delayed(run_combo)(i + 1, fd, bt, st)
        for i, (fd, bt, st) in enumerate(combos)
    )

    return pd.DataFrame(results).sort_values(["buy_f1", "accuracy"], ascending=False)


def get_feature_importance(model, preprocessor, X_train, y_train, X_test, y_test, feature_names, model_name):
    """Get top 20 most important features for a given model"""
    try:
        if isinstance(model, LogisticRegression):
            # Use absolute coefficients
            coefficients = model.coef_
            if coefficients.shape[0] == 1:
                importance_values = np.abs(coefficients[0])
            else:
                importance_values = np.abs(coefficients).mean(axis=0)

        elif isinstance(model, (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier)):
            # Use built-in feature importances
            importance_values = model.feature_importances_

        elif isinstance(model, (HistGradientBoostingClassifier, KNeighborsClassifier)):
            # Use permutation importance on transformed data
            X_test_transformed = preprocessor.transform(X_test)
            result = permutation_importance(
                model, X_test_transformed, y_test,
                n_repeats=5, random_state=RANDOM_STATE, scoring='accuracy'
            )
            importance_values = result.importances_mean

        else:
            return None

        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_values
        }).sort_values(by='importance', ascending=False)

        return importance_df.head(20)

    except Exception as e:
        print(f"Could not calculate importance for {model_name}: {e}")
        return None

def create_preprocessing_pipeline(numerical_cols, categorical_cols):
    """Create sklearn pipeline for preprocessing"""
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    return preprocessor

def evaluate_model(y_true, y_pred, model_name):
    """Evaluate model performance and return metrics"""
    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true, y_pred,
        target_names=["SELL (-1)", "HOLD (0)", "BUY (1)"],
        output_dict=True,
        zero_division=0
    )

    return {
        "model": model_name,
        "accuracy": round(accuracy, 4),
        "buy_f1": round(report["BUY (1)"]["f1-score"], 4),
        "sell_f1": round(report["SELL (-1)"]["f1-score"], 4),
        "buy_precision": round(report["BUY (1)"]["precision"], 4),
        "sell_precision": round(report["SELL (-1)"]["precision"], 4),
    }

def run_backtest(signals, prices, forward_days, starting_cash=STARTING_CASH,
                 position_size=POSITION_SIZE, commission=COMMISSION):
    """Run signal-based and time-based exit strategies. Returns metrics for each."""
    strategies = {}

    for strategy in ("signal", "time"):
        cash             = starting_cash
        shares           = 0
        entry_price      = 0.0
        exit_idx         = None
        trade_log        = []
        portfolio_values = []

        dates  = list(prices.index)
        closes = list(prices.values)

        for i, (date, price) in enumerate(zip(dates, closes)):
            signal = signals.get(date, 0)

            if strategy == "time" and shares > 0 and exit_idx is not None and i >= exit_idx:
                proceeds = shares * price - commission
                pnl      = proceeds - shares * entry_price
                trade_log.append({"pnl": pnl, "pnl_pct": (price - entry_price) / entry_price * 100})
                cash        += proceeds
                shares       = 0
                entry_price  = 0.0
                exit_idx     = None

            elif strategy == "signal" and signal == -1 and shares > 0:
                proceeds = shares * price - commission
                pnl      = proceeds - shares * entry_price
                trade_log.append({"pnl": pnl, "pnl_pct": (price - entry_price) / entry_price * 100})
                cash        += proceeds
                shares       = 0
                entry_price  = 0.0

            if signal == 1 and shares == 0 and cash > 0:
                shares_bought = int(cash * position_size // price)
                if shares_bought > 0:
                    cash        -= shares_bought * price + commission
                    shares       = shares_bought
                    entry_price  = price
                    if strategy == "time":
                        exit_idx = i + forward_days

            portfolio_values.append(cash + shares * price)

        if shares > 0:
            price    = closes[-1]
            proceeds = shares * price - commission
            pnl      = proceeds - shares * entry_price
            trade_log.append({"pnl": pnl, "pnl_pct": (price - entry_price) / entry_price * 100})
            cash += proceeds

        n_trades = len(trade_log)
        wins     = [t for t in trade_log if t["pnl"] > 0]
        losses   = [t for t in trade_log if t["pnl"] < 0]

        port      = np.array(portfolio_values)
        daily_ret = np.diff(port) / port[:-1]
        sharpe    = round(daily_ret.mean() / daily_ret.std() * np.sqrt(252), 2) if daily_ret.std() > 0 else 0.0
        roll_max  = np.maximum.accumulate(port)
        max_dd    = round(((port - roll_max) / roll_max).min() * 100, 2)

        strategies[strategy] = {
            "final_value":      round(cash, 2),
            "total_return_pct": round((cash - starting_cash) / starting_cash * 100, 2),
            "n_trades":         n_trades,
            "win_rate":         round(len(wins) / n_trades * 100 if n_trades > 0 else 0, 1),
            "avg_win_pct":      round(np.mean([t["pnl_pct"] for t in wins])   if wins   else 0.0, 2),
            "avg_loss_pct":     round(np.mean([t["pnl_pct"] for t in losses]) if losses else 0.0, 2),
            "sharpe":           sharpe,
            "max_drawdown_pct": max_dd,
        }

    strategies["buy_hold_pct"] = round(
        (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0] * 100, 2
    )
    return strategies


def print_backtest_results(model_name, res):
    sig = res["signal"]
    tim = res["time"]
    bh  = res["buy_hold_pct"]
    print(f"\n  Backtest — {model_name}")
    print(f"  {'Metric':<28} {'Signal Exit':>14} {'Time Exit':>14}")
    print(f"  {'-'*56}")
    print(f"  {'Total return':<28} {sig['total_return_pct']:>13.2f}% {tim['total_return_pct']:>13.2f}%")
    print(f"  {'Final value ($10k start)':<28} ${sig['final_value']:>12,.2f} ${tim['final_value']:>12,.2f}")
    print(f"  {'Trades':<28} {sig['n_trades']:>14} {tim['n_trades']:>14}")
    print(f"  {'Win rate':<28} {sig['win_rate']:>13.1f}% {tim['win_rate']:>13.1f}%")
    print(f"  {'Avg win':<28} {sig['avg_win_pct']:>13.2f}% {tim['avg_win_pct']:>13.2f}%")
    print(f"  {'Avg loss':<28} {sig['avg_loss_pct']:>13.2f}% {tim['avg_loss_pct']:>13.2f}%")
    print(f"  {'Buy & hold benchmark':<28} {bh:>13.2f}%")


def run_walk_forward(data, prices, numerical_cols, categorical_cols):
    """Walk-forward validation with expanding training windows using HistGradientBoosting."""
    X_full = data.drop('target_label', axis=1)
    y_full = data['target_label']

    n          = len(data)
    min_train  = int(n * WF_MIN_TRAIN_PCT)
    remaining  = n - min_train
    window     = remaining // WF_N_WINDOWS

    if window < 50:
        print("Not enough data for walk-forward with these settings — reduce WF_N_WINDOWS.")
        return

    print(f"\n{'='*60}")
    print(f"WALK-FORWARD VALIDATION  ({WF_N_WINDOWS} windows, HistGradientBoosting)")
    print(f"{'='*60}")

    preprocessor = create_preprocessing_pipeline(numerical_cols, categorical_cols)
    wf_results   = []

    for i in range(WF_N_WINDOWS):
        train_end  = min_train + i * window
        test_start = train_end
        test_end   = min(test_start + window, n)

        if test_end - test_start < 30:
            break

        X_train     = X_full.iloc[:train_end]
        X_test      = X_full.iloc[test_start:test_end]
        y_train     = y_full.iloc[:train_end]
        y_test      = y_full.iloc[test_start:test_end]
        prices_test = prices.iloc[test_start:test_end]

        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', HistGradientBoostingClassifier(random_state=RANDOM_STATE))
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = evaluate_model(y_test, y_pred, f"window_{i+1}")
        bt      = run_backtest(pd.Series(y_pred, index=X_test.index), prices_test, FORWARD_DAYS)
        alpha   = round(bt["time"]["total_return_pct"] - bt["buy_hold_pct"], 2)

        train_start_str = data.index[0].date()
        train_end_str   = data.index[train_end - 1].date()
        test_start_str  = data.index[test_start].date()
        test_end_str    = data.index[test_end - 1].date()

        print(f"\nWindow {i+1}: Train {train_start_str} → {train_end_str} | Test {test_start_str} → {test_end_str}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}  Buy F1: {metrics['buy_f1']:.4f}  Sell F1: {metrics['sell_f1']:.4f}  Buy Precision: {metrics['buy_precision']:.4f}")
        print(f"  Time Return: {bt['time']['total_return_pct']:+.2f}%  Buy&Hold: {bt['buy_hold_pct']:+.2f}%  Alpha: {alpha:+.2f}%  Sharpe: {bt['time']['sharpe']:.2f}  Win Rate: {bt['time']['win_rate']:.1f}%")

        wf_results.append({
            "window":        i + 1,
            "train_rows":    train_end,
            "test_rows":     test_end - test_start,
            "accuracy":      metrics["accuracy"],
            "buy_f1":        metrics["buy_f1"],
            "sell_f1":       metrics["sell_f1"],
            "buy_precision": metrics["buy_precision"],
            "time_return%":  bt["time"]["total_return_pct"],
            "buy_hold%":     bt["buy_hold_pct"],
            "alpha%":        alpha,
            "sharpe":        bt["time"]["sharpe"],
            "win_rate%":     bt["time"]["win_rate"],
        })

    if not wf_results:
        return

    df             = pd.DataFrame(wf_results)
    positive_alpha = (df["alpha%"] > 0).sum()

    print(f"\n{'='*60}")
    print(f"WALK-FORWARD SUMMARY")
    print(f"{'='*60}")
    print(df.to_string(index=False))
    print(f"\n  Positive alpha windows : {positive_alpha}/{len(df)}")
    print(f"  Avg alpha              : {df['alpha%'].mean():+.2f}%")
    print(f"  Avg sharpe             : {df['sharpe'].mean():.2f}")
    print(f"  Avg buy precision      : {df['buy_precision'].mean():.4f}")
    print(f"  Avg win rate           : {df['win_rate%'].mean():.1f}%")


def main():
    # Load and preprocess data
    print(f"Loading data for {TARGET_STOCK}...")
    data = load_and_preprocess_data(training_data_file)
    raw_prices = pd.read_csv(training_data_file, parse_dates=["Date"], index_col="Date")
    prices = raw_prices.loc[data.index, "target_stock_close"]

    print(f"Dataset shape: {data.shape}")

    counts = data["target_label"].value_counts()
    total  = counts.sum()
    label_names = {1: "BUY (1)", -1: "SELL (-1)", 0: "HOLD (0)"}
    print(f"\n{'Class':<12} {'Count':>6}  {'Percentage':>10}")
    print("-" * 32)
    for cls in [1, -1, 0]:
        n   = counts.get(cls, 0)
        pct = n / total * 100
        print(f"{label_names[cls]:<12} {n:>6}  {pct:>9.1f}%")
    print(f"{'Total':<12} {total:>6}")

    rarest_pct = counts.min() / total * 100
    ratio      = counts.max() / counts.min()
    if rarest_pct < 10:
        advice = f"IMPORTANT — rarest class is {rarest_pct:.1f}% (ratio {ratio:.1f}x). class_weight='balanced' is recommended."
    elif rarest_pct < 20 and ratio > 5:
        advice = f"CONSIDER — rarest class is {rarest_pct:.1f}% (ratio {ratio:.1f}x). class_weight='balanced' may help."
    else:
        advice = f"OK — rarest class is {rarest_pct:.1f}% (ratio {ratio:.1f}x). class_weight='balanced' not needed."
    print(f"\nClass balance: {advice}\n")

    # Separate features and target
    X = data.drop('target_label', axis=1)
    y = data['target_label']

    # Identify column types
    numerical_cols = [col for col in X.columns if X[col].dtype in ['int64', 'float64']]
    categorical_cols = [col for col in X.columns if X[col].dtype == 'object']

    print(f"Numerical features: {len(numerical_cols)}")
    print(f"Categorical features: {len(categorical_cols)}")

    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(numerical_cols, categorical_cols)

    # Define classifiers
    classifiers = [
        LogisticRegression(max_iter=MAX_ITER),
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        RandomForestClassifier(random_state=RANDOM_STATE),
        KNeighborsClassifier(n_neighbors=N_NEIGHBORS),
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        HistGradientBoostingClassifier(random_state=RANDOM_STATE,)
    ]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    prices_test = prices.loc[X_test.index]

    print(f"\nTraining on {len(X_train)} samples, testing on {len(X_test)} samples")

    # Train and evaluate models
    results = []
    backtest_summary = []
    trained_models_dir.mkdir(exist_ok=True)

    for classifier in classifiers:
        model_name = type(classifier).__name__.lower() + "_pipeline"
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print('='*60)

        # Create and train pipeline
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', classifier)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Evaluate
        metrics = evaluate_model(y_test, y_pred, model_name)
        results.append(metrics)

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"BUY F1-Score: {metrics['buy_f1']:.4f}")
        print(f"SELL F1-Score: {metrics['sell_f1']:.4f}")

        bt = run_backtest(pd.Series(y_pred, index=X_test.index), prices_test, FORWARD_DAYS)
        print_backtest_results(model_name, bt)
        backtest_summary.append({
            "model":              model_name,
            # "signal_return%":     bt["signal"]["total_return_pct"],
            # "signal_alpha%":      round(bt["signal"]["total_return_pct"] - bt["buy_hold_pct"], 2),
            # "signal_sharpe":      bt["signal"]["sharpe"],
            # "signal_maxdd%":      bt["signal"]["max_drawdown_pct"],
            # "signal_trades":      bt["signal"]["n_trades"],
            # "signal_winrate%":    bt["signal"]["win_rate"],
            # "signal_avgwin%":     bt["signal"]["avg_win_pct"],
            # "signal_avgloss%":    bt["signal"]["avg_loss_pct"],
            "time_return%":       bt["time"]["total_return_pct"],
            "time_alpha%":        round(bt["time"]["total_return_pct"] - bt["buy_hold_pct"], 2),
            "time_sharpe":        bt["time"]["sharpe"],
            "time_maxdd%":        bt["time"]["max_drawdown_pct"],
            "time_trades":        bt["time"]["n_trades"],
            "time_winrate%":      bt["time"]["win_rate"],
            "time_avgwin%":       bt["time"]["avg_win_pct"],
            "time_avgloss%":      bt["time"]["avg_loss_pct"],
            "buy_hold%":          bt["buy_hold_pct"],
        })

        # Get feature importance
        model = pipeline.named_steps['model']

        # Get transformed feature names
        if categorical_cols:
            cat_features = list(pipeline.named_steps['preprocessor']
                              .named_transformers_['cat']['encoder']
                              .get_feature_names_out(categorical_cols))
        else:
            cat_features = []

        feature_names = numerical_cols + cat_features

        importance_df = get_feature_importance(
            model, preprocessor, X_train, y_train, X_test, y_test, feature_names, model_name
        )

        # if importance_df is not None:
        #     print(f"\nTop 20 Important Features for {model_name}:")
        #     for i, row in importance_df.iterrows():
        #         print(f"{i+1:2d}. {row['feature']} (importance: {row['importance']:.4f})")
        # else:
        #     print("Feature importance not available for this model type.")

        # Save model
        model_path = trained_models_dir / f"{model_name}.joblib"
        joblib.dump(pipeline, model_path)
        # print(f"Model saved to {model_path}")

    # Summary results
    print(f"\n{'='*60}")
    print("MODEL COMPARISON (Sorted by BUY F1-Score)")
    print('='*60)

    results_df = pd.DataFrame(results).sort_values("buy_f1", ascending=False)
    print(results_df.to_string(index=False))

    print(f"\n{'='*60}")
    print("BACKTEST COMPARISON (Sorted by Time Return %)")
    print('='*60)
    bt_df = pd.DataFrame(backtest_summary).sort_values("time_return%", ascending=False)
    print(bt_df.to_string(index=False))

    if RUN_WALK_FORWARD:
        run_walk_forward(data, prices, numerical_cols, categorical_cols)

    # Save metadata
    metadata = {
        "target_stock": TARGET_STOCK,
        "training_data_file": str(training_data_file),
        "forward_days": FORWARD_DAYS,
        "buy_threshold": BUY_THRESHOLD,
        "sell_threshold": SELL_THRESHOLD,
        "numerical_features": numerical_cols,
        "categorical_features": categorical_cols,
        "models_trained": [r["model"] for r in results]
    }

    metadata_path = trained_models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    # Runtime
    end_time = time.perf_counter()
    print(f"\nTotal runtime: {end_time - start_time:.2f} seconds")

def run_label_search():
    total_combos = (
        len(FORWARD_DAYS_OPTIONS) *
        len(BUY_THRESHOLD_OPTIONS) *
        len(SELL_THRESHOLD_OPTIONS)
    )
    print(f"Running label search over {total_combos} total combinations...")

    search_results = search_label_configurations(
        training_data_file,
        forward_days_options=FORWARD_DAYS_OPTIONS,
        buy_threshold_options=BUY_THRESHOLD_OPTIONS,
        sell_threshold_options=SELL_THRESHOLD_OPTIONS
    )
    output_path = working_dir / "label_search_results.csv"
    # search_results.to_csv(output_path, index=False)
    # print(f"\nFull results saved to {output_path}")

    print("\nTop label search results (sorted by BUY F1):")
    print(search_results.head(10).to_string(index=False))

    print("\nTop label search results (sorted by Time Return %):")
    print(search_results.sort_values("time_return%", ascending=False).head(10).to_string(index=False))

    return search_results

if __name__ == "__main__":
    if RUN_LABEL_SEARCH:
        run_label_search()
    else:
        main()