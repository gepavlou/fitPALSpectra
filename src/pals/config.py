from __future__ import annotations

import configparser
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")


def parse_list(value: str, cast: Callable[[str], T] = float) -> list[T]:
    """
    Parse a string like '0.1, 0.2 0.3' into a list of casted values.
    """
    parts = str(value).replace(",", " ").split()
    return [cast(x) for x in parts]


def load_config(path: str | Path = "pals.ini") -> configparser.ConfigParser:
    """
    Load the INI configuration file.
    """
    cfg = configparser.ConfigParser(
        inline_comment_prefixes=(";", "#")
    )
    path = Path(path)
    read_files = cfg.read(path)

    if not read_files:
        raise FileNotFoundError(f"Could not read config file: {path}")

    return cfg