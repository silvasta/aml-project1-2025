from datetime import datetime
from pathlib import Path
from typing import Literal

import polars as pl
import toml
from polars import DataFrame

from .utils import find_project_root, print

# from pick import pick


class ConfigManager:
    """all config from toml, set config_path here"""

    # SET DEFAULT PATH FOR CONFIG HERE
    config_path: Path = Path(".config.toml")

    @classmethod
    def load_config(cls) -> dict:
        """load TOML"""
        print("read config from:", end=" ")
        print(cls.config_path, style="magenta")
        with open(cls.config_path, "r") as f:
            config = toml.load(f)
        return config

    @classmethod
    def change_config_path_and_load(cls, path: Path) -> dict:
        """set new config path and load"""
        cls.config_path = path
        return cls.load_config()

    @classmethod
    def write_config(cls, config, config_path=None) -> None:
        """write TOML"""
        if config_path is None:
            config_path = ConfigManager.config_path
        with open(config_path, "w") as f:
            toml.dump(config, f)
        print("config written to:")
        print(config_path, style="green")


class DataManager:
    # load config and manage paths
    config: dict = ConfigManager.load_config()
    # paths
    data_root: Path = Path(config["paths"]["data_root"])
    data_cwd: Path = data_root
    # files
    x_name: Path = config["files"]["x_name"]
    y_name: Path = config["files"]["y_name"]
    t_name: Path = config["files"]["t_name"]
    # time formating
    timestamp: str = datetime.now().strftime(config["format"]["timestamp"])
    datestamp: str = datetime.now().strftime(config["format"]["datestamp"])

    # store data
    x: DataFrame
    y: DataFrame
    t: DataFrame

    @classmethod
    def change_config(cls, path: Path):
        cls.config: dict = ConfigManager.change_config_path_and_load(path)

    @classmethod
    def get_x_path(cls) -> Path:
        return cls.data_cwd / cls.x_name

    @classmethod
    def get_y_path(cls) -> Path:
        return cls.data_cwd / cls.y_name

    @classmethod
    def get_t_path(cls) -> Path:
        return cls.data_cwd / cls.t_name

    @classmethod
    def set_cwd_from_data_root(cls, path: Path | str = ""):
        cls.set_cwd(cls.data_root / path)

    @classmethod
    def set_cwd_from_project_root(cls, path: Path | str = ""):
        cls.set_cwd(find_project_root() / path)

    @classmethod
    def set_cwd(cls, path: Path):
        if path.exists():
            cls.data_cwd: Path = path
        else:
            print("Path doesn't exists!", style="red")
            raise ValueError(f"invalid cwd folder: {path}")

    @classmethod
    def set_x_y_t(cls, x, y, t):
        cls.x: DataFrame = x
        cls.y: DataFrame = y
        cls.t: DataFrame = t

    @classmethod
    def get_x_y_t(cls):
        return cls.x, cls.y, cls.t

    @classmethod
    def read_single_set(cls, data: Literal["x", "y", "t"]) -> DataFrame:
        match data:
            case "x":
                path: Path = cls.get_x_path()
            case "y":
                path: Path = cls.get_y_path()
            case "t":
                path: Path = cls.get_t_path()
            case _:
                raise ValueError(f"wrong data! {data} not possible")
        return pl.read_csv(path)

    @classmethod
    def load_data(cls):
        x: DataFrame = pl.read_csv(cls.get_x_path())
        y: DataFrame = pl.read_csv(cls.get_y_path())
        t: DataFrame = pl.read_csv(cls.get_t_path())
        print("data loaded from:", end=" ")
        print(cls.data_cwd, style="magenta")
        cls.set_x_y_t(x, y, t)

    @classmethod
    def write_data(cls):
        cls.x.write_csv(cls.get_x_path())
        cls.y.write_csv(cls.get_y_path())
        cls.t.write_csv(cls.get_t_path())

    @classmethod
    def create_folder_cwd(
        cls,
        folder_name: str,
        use_timestamp: bool = False,
    ):
        """create folder at cwd and move cwd to new folder"""
        if use_timestamp:
            folder_name: str = f"{cls.timestamp}-{folder_name}"
        new_folder: Path = cls.create_folder(folder_name, cls.data_cwd)
        cls.data_cwd: Path = new_folder

    @staticmethod
    def create_folder(
        folder_name: str,
        folder_root: Path = find_project_root(),
        use_timestamp: bool = False,
    ) -> Path:
        """create folder at project root or custom path"""
        folder: Path = folder_root / folder_name
        if folder.exists():
            print("project folder already exists!", style="red")
            raise ValueError(f"existing folder at: {folder}")
        else:
            Path(folder).mkdir(parents=True)
            print("new folder created!", style="green")
            print(f"created folder at: {folder}")
            return folder

    @staticmethod
    def read_file(path: Path) -> str:
        with open(path) as f:
            text = f.read()
        return text

    # @staticmethod
    # def set_conversation(conversation_name: str):
    #     DataManager.conversation_name = conversation_name
    #     DataManager.conversation = DataManager.conversation_root / conversation_name
    #     DataManager.config["conversation"]["name"] = conversation_name
    #     ConfigManager.write_config(DataManager.config)

    # @staticmethod
    # def pick_conversation() -> str:
    #     """
    #     Show all conversation to pick the new that will be set
    #     """
    #     conversations = [c.stem for c in DataManager.conversation_root.glob("*")]
    #     title = "Choose a conversation that will be set:"
    #     option, index = pick(conversations, title)
    #     print(f"You chose {option}")
    #     return option
