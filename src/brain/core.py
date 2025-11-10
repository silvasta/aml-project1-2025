from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from polars import DataFrame
from scipy.stats import pearsonr
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    mutual_info_regression,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_manager import DataManager as D
from .utils import print


@dataclass
class OutlierParam:
    method: str
    n_estimators: int
    contamination: float
    random_state: int

    def get_folder_name(self, with_timestamp=False) -> str:
        n = str(self.n_estimators)
        c = str(self.contamination)
        r = str(self.random_state)
        params: str = "-".join([n, c, r])
        if with_timestamp:
            name: str = "_".join([self.method, D.timestamp, params])
        else:
            name: str = "_".join([self.method, params])
        return name


@dataclass
class SelectionParams:
    method: str
    top_k: int = 100
    relevance_threshold: float = 0.01
    corr_threshold: float = 0.9
    random_state: int = 72

    def get_folder_name(self, with_timestamp=False) -> str:
        if self.method == "stacked":
            return self.method
        k = str(self.top_k)
        rt = str(self.relevance_threshold)
        ct = str(self.corr_threshold)
        r = str(self.random_state)
        params: str = "-".join([k, rt, ct, r])
        if with_timestamp:
            name: str = "_".join([self.method, D.timestamp, params])
        else:
            name: str = "_".join([self.method, params])
        return name


# use this to select params and folders

fill_methods = [
    "mean",
    "median",
]

outlier_methods = [
    OutlierParam("IsolationForest", 100, 0.05, 72),
    OutlierParam("IsolationForest", 100, 0.07, 72),
    OutlierParam("IsolationForest", 100, 0.085, 53),
    OutlierParam("IsolationForest", 100, 0.11, 72),
]

select_methods = [
    SelectionParams(method="correlation", top_k=200, relevance_threshold=0.01),
    SelectionParams(method="correlation", top_k=100, relevance_threshold=0.01),
    SelectionParams(method="random_forest", top_k=200, relevance_threshold=0.001),
    SelectionParams(method="random_forest", top_k=100, relevance_threshold=0.001),
    SelectionParams(method="stacked"),
]


def random_forest_regressor(x, y, t, k):
    # Pipeline: Scaling + RandomForestRegressor (scaling optional but good practice)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(random_state=72)),
        ]
    )

    # Hyperparam grid (tune key params for trees)
    param_grid = {
        "regressor__n_estimators": [100, 150, 200, 300],
        "regressor__max_depth": [None, 10, 15, 20, 30],
        "regressor__min_samples_split": [2, 4, 6],
    }

    # Grid search with CV (5-fold, R2 scoring)
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        # HACK: use min sqrt(n),10 or other argument config for k
        cv=KFold(n_splits=k, shuffle=True, random_state=72),
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(x, y)

    # Get CV results
    best_model = grid_search.best_estimator_
    cv_scores = cross_val_score(
        best_model,
        x,
        y,
        cv=KFold(n_splits=k, shuffle=True, random_state=72),
        scoring="r2",
    )
    print(f"Best params: {grid_search.best_params_}")
    score = np.mean(cv_scores)
    print(f"Mean CV R2: {score:.4f} (std: {np.std(cv_scores):.4f})")

    best_model.fit(x, y)
    return best_model.predict(t), score


def ridge_regressor(x, y, t, k):
    # Pipeline: Scaling + Ridge Regression
    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", Ridge())])

    # Hyperparam grid (tune alpha for regularization strength)
    param_grid = {"regressor__alpha": [0.1, 1.0, 10.0, 100.0]}

    # Grid search with CV (5-fold, R2 scoring)
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=KFold(n_splits=k, shuffle=True, random_state=72),
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(x, y)

    # Get CV results
    best_model = grid_search.best_estimator_
    cv_scores = cross_val_score(
        best_model,
        x,
        y,
        cv=KFold(n_splits=k, shuffle=True, random_state=72),
        scoring="r2",
    )
    print(f"Best params: {grid_search.best_params_}")
    score = np.mean(cv_scores)
    print(f"Mean CV R2: {score:.4f} (std: {np.std(cv_scores):.4f})")

    # Final train on full data and predict on test
    best_model.fit(x, y)
    return best_model.predict(t), score


def train_and_predict():
    """remove redundant or irrelevant features"""
    train_methods = {
        "ridge_regresssion": ridge_regressor,
        "random_forest": random_forest_regressor,
    }
    # WARN: logging!
    #     - better idea for loop? in advance? progress bar!
    for f in fill_methods:
        for o in outlier_methods:
            for s in select_methods:
                parent_path = Path(f) / o.get_folder_name() / s.get_folder_name()
                D.set_cwd_from_data_root(parent_path)
                D.load_data()
                x = D.x.to_numpy()  # train samples with features
                y = D.y.to_numpy().ravel()  # true predictions for train samples
                t = D.t.to_numpy()  # test set
                for method, func in train_methods.items():
                    for k in [5, 9, 14]:
                        prediction, score = func(x, y, t, k)
                        ids = np.arange(len(prediction), dtype=np.int64)
                        p = DataFrame({"id": ids, "y": prediction})
                        # TODO: file name creation at central (config enum?) place
                        p.write_csv(D.data_cwd / f"{k}_{method}_{score:.4f}.csv")


def select_with_correlation(
    x: pl.DataFrame,
    y: pl.DataFrame,
    t: pl.DataFrame,
    task_param: SelectionParams,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if task_param.method != "correlation":
        raise ValueError("Invalid method for this function")

    # Convert to numpy for sklearn compatibility
    y_np = y.to_numpy().ravel()

    # Step 1: Remove redundant features (high pairwise correlation)
    corr_matrix = x.to_pandas().corr().abs()  # Polars corr() + pandas for ease
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [
        column
        for column in upper.columns
        if any(upper[column] > task_param.corr_threshold)
    ]
    selected_cols = [col for col in x.columns if col not in to_drop]
    print(
        f"Removed {len(to_drop)} redundant features (high corr > {task_param.corr_threshold})"
    )

    # Apply to x and t
    x_reduced = x.select(selected_cols)
    t_reduced = t.select(selected_cols)
    x_reduced_np = x_reduced.to_numpy()

    # Step 2: Score for relevance with Mutual Information, select top-K
    mi_scores = mutual_info_regression(
        x_reduced_np, y_np, random_state=task_param.random_state
    )
    selector = SelectKBest(
        score_func=lambda X, y: mi_scores,
        k=min(task_param.top_k, x_reduced_np.shape[1]),
    )
    selector.fit(x_reduced_np, y_np)
    selected_mask = selector.get_support()
    final_selected_cols = [
        col for col, keep in zip(x_reduced.columns, selected_mask) if keep
    ]
    print(f"Selected {len(final_selected_cols)} features after MI scoring")

    # Apply final selection
    x_select = x_reduced.select(final_selected_cols)
    t_select = t_reduced.select(final_selected_cols)

    return x_select, t_select


def select_with_forrest(
    x: pl.DataFrame,
    y: pl.DataFrame,
    t: pl.DataFrame,
    task_param: SelectionParams,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if task_param.method != "random_forest":
        raise ValueError("Invalid method for this function")

    # Convert to numpy for sklearn
    x_np = x.to_numpy()
    y_np = y.to_numpy().ravel()

    # Fit RandomForest to get importances (handles redundancy/irrelevance)
    model = RandomForestRegressor(
        n_estimators=100,  # Tune if needed
        random_state=task_param.random_state,
        n_jobs=-1,  # Parallelize
    )
    model.fit(x_np, y_np)

    # Select features above threshold or top-K
    selector = SelectFromModel(
        model,
        threshold=task_param.relevance_threshold,
        prefit=True,
        max_features=task_param.top_k,
    )
    selected_mask = selector.get_support()
    selected_cols = [col for col, keep in zip(x.columns, selected_mask) if keep]
    print(f"Selected {len(selected_cols)} features from RF importances")

    # Apply to x and t
    x_select = x.select(selected_cols)
    t_select = t.select(selected_cols)

    return x_select, t_select


def select_correlation_and_forest(
    x: pl.DataFrame,
    y: pl.DataFrame,
    t: pl.DataFrame,
    task_param: SelectionParams,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # set params for combined
    corr_param = SelectionParams(
        method="correlation", top_k=200, relevance_threshold=0.01
    )
    forest_param = SelectionParams(
        method="random_forest", top_k=100, relevance_threshold=0.001
    )
    # pipeline for both methods
    x_select, t_select = select_with_correlation(
        x,
        y,
        t,
        corr_param,
    )
    x_select, t_select = select_with_forrest(
        x_select,
        y,
        t_select,
        forest_param,
    )
    return x_select, t_select


def select_features():
    """remove redundant or irrelevant features"""
    select = {
        "correlation": select_with_correlation,
        "random_forest": select_with_forrest,
        "stacked": select_correlation_and_forest,
    }
    for fill in fill_methods:
        for outlier in outlier_methods:
            parent_path = Path(fill) / outlier.get_folder_name()
            D.set_cwd_from_data_root(parent_path)
            D.load_data()
            x: DataFrame = D.x.drop("id")  # train samples with features
            y: DataFrame = D.y.drop("id")  # true predictions for train samples
            t: DataFrame = D.t.drop("id")  # test set
            for select_param in select_methods:
                D.set_cwd_from_data_root(parent_path)
                if (D.data_cwd / select_param.get_folder_name()).exists():
                    print(
                        "folder alredy exists!",
                        select_param.get_folder_name(),
                        style="red",
                    )
                    continue
                # execute task
                x_select, t_select = select[select_param.method](x, y, t, select_param)
                print_compare_all(x, y, t, x_select, y, t_select)
                # Update DataManager and save
                print(select_param.get_folder_name())
                D.create_folder_cwd(select_param.get_folder_name())
                D.set_x_y_t(x_select, y, t_select)
                D.write_data()


def remove_with_forrest(x: DataFrame, y: DataFrame, param: OutlierParam):
    """use IsolationForest to  remove outliers"""
    x_np: np.ndarray = x.to_numpy()
    y_np: np.ndarray = y.to_numpy()
    # create model and train
    model = IsolationForest(
        n_estimators=param.n_estimators,
        contamination=param.contamination,
        random_state=param.random_state,
    )
    model.fit(x_np[:, 1:])
    # Predict: -1 = outlier, 1 = inlier
    predictions = model.predict(x_np[:, 1:])
    # Get indices of inliers (non-outliers)
    inlier_indices = np.where(predictions == 1)[0]
    # remove outliers in x,y
    x_clean_np = x_np[inlier_indices]
    y_clean_np = y_np[inlier_indices]
    # Convert back to Polars DataFrames (if you want to stick with Polars)
    x_clean = pl.DataFrame(x_clean_np, schema=x.columns)
    y_clean = pl.DataFrame(y_clean_np, schema=y.columns)
    return x_clean, y_clean


def remove_outliers():
    """removes outliers and write new datasets"""
    # TODO: other removing strategies? LOF?
    # from sklearn.neighbors import LocalOutlierFactor
    # model = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)
    remove = {
        "IsolationForest": remove_with_forrest,
    }
    for fill in fill_methods:
        D.set_cwd_from_data_root(fill)
        D.load_data()
        x: DataFrame = D.x  # train samples with features
        y: DataFrame = D.y  # true predictions for train samples
        t: DataFrame = D.t  # test set
        for outlier_param in outlier_methods:
            if (D.data_cwd / outlier_param.get_folder_name()).exists():
                print(
                    "folder alredy exists!",
                    outlier_param.get_folder_name(),
                    style="red",
                )
                continue
            x_clean, y_clean = remove[outlier_param.method](x, y, outlier_param)
            print_compare_all(x, y, t, x_clean, y_clean, t)
            # Update DataManager and save
            D.set_x_y_t(x_clean, y_clean, t)
            D.create_folder_cwd(outlier_param.get_folder_name())
            D.write_data()


def print_compare_all(x, y, t, x_new, y_new, t_new):
    # Print new shapes to verify
    print("x:", x.shape, x_new.shape)
    print("y:", y.shape, y_new.shape)
    print("t:", t.shape, t_new.shape)
    print(f"ratio x[0]: {x_new.shape[0] / x.shape[0]}")
    print(f"ratio x[1]: {x_new.shape[1] / x.shape[1]}")


def fill_missing_values():
    """Use polars functions to fill up values"""
    fill = {
        "mean": fill_mean,
        "median": fill_median,
    }
    # NOTE: polars strategies: {None, ‘forward’, ‘backward’, ‘min’, ‘max’, ‘mean’, ‘zero’, ‘one’}
    for method in fill_methods:
        D.set_cwd_from_data_root("")
        D.load_data()
        # apply changes
        x: DataFrame = fill[method](D.x)
        y: DataFrame = fill[method](D.y)
        t: DataFrame = fill[method](D.t)
        D.create_folder_cwd(method)
        D.set_x_y_t(x, y, t)
        D.write_data()


def fill_mean(df: DataFrame) -> DataFrame:
    return df.with_columns(pl.all().fill_null(strategy="mean"))


def fill_median(df: DataFrame) -> DataFrame:
    return df.with_columns(pl.all().fill_null(pl.all().median()))


def show_data(
    # TODO: synchronize show_folder with show_null
    data: Literal["x", "y", "t"],
    func: Callable,
    path: str | Path | None = None,
):
    if path is None:
        D.set_cwd_from_data_root()
    else:
        D.set_cwd_from_project_root(path)
    print(f"Show data for {data}", style="green")
    print("folder: ", end="")
    print(D.data_cwd, style="magenta")
    # final data print
    print(func(D.read_single_set(data)))


def show_shapes(df: DataFrame):
    return df.shape


def show_full(df: DataFrame) -> DataFrame:
    return df


class ShowStat(Enum):
    SS = "show_shapes"
    SF = "show_full"

    # trick because of typer, cli arguments terrible
    def __init__(self, val):
        self.val = val

    @property
    def value(self):
        return self.name

    def get_func(self):
        match self.value:
            case "SS":
                func = show_shapes
            case "SF":
                func = show_full

        return func


def show_folder_stat(
    mode: ShowStat = ShowStat.SS,
    path: str | None = None,
):
    print(path)
    # TODO: synchronize show_folder with show_null
    for s in ["x", "y", "t"]:
        show_data(s, mode.get_func(), path)  # ty:ignore


def null_per_col_stacked(df) -> DataFrame:
    print("null per column, stacked as new row")
    return df.hstack(null_per_col(df))


def null_per_col(df) -> DataFrame:
    print("null per column")
    result: DataFrame = (
        df.transpose()
        .select(pl.all().is_null().sum())
        .transpose()
        .rename({"column_0": "null_count"})
    )
    print(result.sum())
    return result


def null_per_row(df) -> DataFrame:
    print("null per row")
    return df.select(pl.all().is_null().sum())


def null_per_row_dict(df) -> dict[str, int]:
    print("null per row, as dict")
    return null_per_row(df).to_dicts()[0]


class ShowNull(Enum):
    # NCS: Callable = null_per_col_stacked
    # NC: Callable = null_per_col
    # NR: Callable = null_per_row
    # NRD: Callable = null_per_row_dict
    NCS = "null_per_col_stacked"
    NC = "null_per_col"
    NR = "null_per_row"
    NRD = "null_per_row_dict"

    # trick because of typer, cli arguments terrible
    def __init__(self, val):
        self.val = val

    @property
    def value(self):
        return self.name

    def get_func(self):
        match self.value:
            case "NCS":
                func = null_per_col_stacked
            case "NC":
                func = null_per_col
            case "NR":
                func = null_per_row
            case "NRD":
                func = null_per_row_dict
        return func


# WARN: datapaths as glob, handed in as config
datapaths = [
    "data/mean/IsolationForest_100-0.085-53/random_forest_100-0.001-0.9-72/14_random_forest_0.5304.csv",
    "data/median/IsolationForest_100-0.085-53/random_forest_100-0.001-0.9-72/9_random_forest_0.5283.csv",
    "data/mean/IsolationForest_100-0.085-53/random_forest_100-0.001-0.9-72/9_random_forest_0.5275.csv",
]


def averaging_final_predictions():
    # TODO: selection method as (enum?) config, and seperat function
    # if select_diverse:
    #     datapaths = select_diverse_predictions(
    #         min_cv=0.505, max_models=12, max_corr=0.992
    #     )
    single_predictions = []
    scores = []
    for path in datapaths:
        # Extract score from filename
        basename = Path(path).stem
        score_str = basename.split("_")[-1].replace(".csv", "")
        try:
            score = float(score_str)
        except ValueError:
            raise ValueError(f"Could not extract score from filename: {basename}")
        df = pl.read_csv(path).rename({"y": f"y_{score}"})
        single_predictions.append(df)
        scores.append(score)
        # scores.append((score - 0.5) ** 2)
        # scores.append(score - 0.5)

    # combine
    combined = single_predictions[0]
    for df in single_predictions[1:]:
        # Use inner if ids match perfectly,outer if not
        combined = combined.join(df, on="id", how="inner")

    y_columns = [col for col in combined.columns if col.startswith("y_")]

    # TODO: stats as function, maybe in DataManager or in show
    # Basic stats (mean, std, min, max, etc.)
    # stats = combined.select(y_columns).describe()
    # print("Statistics of the combined 'y' columns:")
    # print(stats)

    # TODO: averaging methods as single functions

    # Simple average
    combined = combined.with_columns(simple_avg_y=pl.mean_horizontal(pl.col(y_columns)))

    # Weighted average
    scores_weighted = [(s - 0.5) for s in scores]
    # scores_weighted = [(s - 0.5) ** 2 for s in scores]
    total_weight = sum(scores_weighted)
    weighted = sum(
        pl.col(y_columns[i]) * (scores_weighted[i] / total_weight)
        for i in range(len(y_columns))
    )
    combined = combined.with_columns(weighted_avg_y=weighted)

    # Normalized
    magnitude = np.linalg.norm(np.array(scores))
    normalized = np.array(scores) / magnitude
    total_norm = sum(normalized)
    weighted = sum(
        pl.col(y_columns[i]) * normalized[i] / total_norm for i in range(len(y_columns))
    )
    combined = combined.with_columns(weighted_norm_y=weighted)

    # Exponential weighting
    min_score = min(scores)
    k = 15  # Tune: higher k = more emphasis on top scores
    exp_weights = [np.exp(k * (s - min_score)) for s in scores]
    total_exp = sum(exp_weights)
    weighted_exp = sum(
        pl.col(y_columns[i]) * (exp_weights[i] / total_exp)
        for i in range(len(y_columns))
    )
    combined = combined.with_columns(weighted_exp_y=weighted_exp)

    # show data
    print(combined.describe())

    # SELECT 1 option
    # TODO: averaging as config value
    mode: str = "simple_avg_y"
    # mode: str = "weighted_avg_y"
    # mode: str = "weighted_norm_y"
    # mode: str = "weighted_exp_y"
    # SELECT name
    output_name: str = "data/sumBest3.csv"
    # combine and write
    final = combined.select(["id", mode])
    final.write_csv(output_name)
    print(f"write {mode} to:", end=" ")
    print(output_name, style="magenta")


def select_diverse_predictions(min_cv=0.505, max_models=15, max_corr=0.95):
    # TODO: datapaths as argument, proper assignment
    all_paths = datapaths
    # Load all predictions
    preds = []
    scores = []
    for path in all_paths:
        basename = Path(path).stem
        score_str = basename.split("_")[-1].replace(".csv", "")
        try:
            score = float(score_str)
            if score < min_cv:
                continue  # Skip low quality
        except ValueError:
            continue
        df = pl.read_csv(path).select("y")
        preds.append(df["y"].to_numpy())
        scores.append(score)
    if not preds:
        raise ValueError("No valid predictions found.")

    # Sort by descending CV score
    sorted_idx = np.argsort(scores)[::-1]
    preds = [preds[i] for i in sorted_idx]
    sorted_paths = [all_paths[i] for i in sorted_idx]
    scores = [scores[i] for i in sorted_idx]

    # Greedy selection: Start with best, add if not correlate to much
    selected_idx = [0]  # Start with highest score
    for i in range(1, len(preds)):
        if len(selected_idx) >= max_models:
            break
        current_preds = np.mean([preds[j] for j in selected_idx], axis=0)
        corr, _ = pearsonr(current_preds, preds[i])
        if corr < max_corr:
            selected_idx.append(i)

    return [sorted_paths[i] for i in selected_idx]
