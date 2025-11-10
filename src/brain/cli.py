from typing import Literal

import typer

from .core import (
    ShowNull,
    ShowStat,
    averaging_final_predictions,
    fill_missing_values,
    remove_outliers,
    select_features,
    show_data,
    show_folder_stat,
    train_and_predict,
)
from .utils import print

# TODO: for next time
# - log! proper logging
# - param handling
# HACK:
# - result handling as experiments with folder
# - used configs written as yaml,toml, whatever but not in filename

app = typer.Typer()

print("loading CLI")


def main() -> None:
    print("start brain age detection!")
    app()


@app.command("tp")
#  TODO: progress bar!!!!
#  --dry-run for calculation of total loops!!!!!!!!!
def train_predict():
    """train model, predict on test set"""
    print("start model training")
    train_and_predict()


@app.command("select")
def select_best_features():
    """remove irrelevant and redundant features"""
    print("select features")
    select_features()


@app.command("o")
def outlier():
    """remove outliers in data"""
    print("detect outliers")
    remove_outliers()


@app.command("fill")
def fill_null():
    """replace missing values with mean, median,..."""
    print("fill")
    fill_missing_values()


@app.command("sf")
def show_folder_data_statistic(
    # TODO: synchronize show_folder with show_null
    mode: ShowStat = ShowStat.SS,
    # data: Literal["x", "y", "t"] = "x",
    path: str | None = None,
):
    """show data of files in folder"""
    show_folder_stat(mode, path)


@app.command("sn")
def show_null(
    # TODO: synchronize show_folder with show_null
    mode: ShowNull = ShowNull.NCS,
    data: Literal["x", "y", "t"] = "x",
    path: str | None = None,
    # path="",
):
    """show nulls in data"""
    print(mode.get_func())
    show_data(func=mode.get_func(), data=data, path=path)


@app.command("a")
def averaging():
    # TODO: averaging as config param
    # - model/prediction selection as argument
    "testing"
    averaging_final_predictions()


@app.command()
def t():
    "testing"
    print("start with test")
