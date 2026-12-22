"""Server configuration shared by the app and the optional evaluation CLI."""
import os
from pathlib import Path

from dotenv import dotenv_values


def setting(name):
    if name in os.environ:
        return os.environ[name]
    return dotenv_values(Path(__file__).with_name(".env"), interpolate=False).get(name)


def development_enabled():
    return setting("MODELLENS_MODE") == "development"
