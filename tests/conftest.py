from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from common.config import DataPaths
from pipelines.examples import run_examples
from pipelines.features import run_features
from pipelines.prepare import run_prepare
from pipelines.spark_session import create_spark_session

FIXTURES_DIR = Path(__file__).parent / "fixtures"
RAW_FILES = ("articles.csv", "customers.csv", "transactions_train.csv")


def copy_raw_fixtures(data_dir: Path) -> DataPaths:
    paths = DataPaths(data_dir)
    paths.raw_dir.mkdir(parents=True)
    for name in RAW_FILES:
        shutil.copy(FIXTURES_DIR / name, paths.raw_dir / name)
    return paths


@pytest.fixture(scope="session")
def spark():
    session = create_spark_session(
        "recommender-tests", driver_memory="2g", shuffle_partitions=4, master="local[2]"
    )
    yield session
    session.stop()


@pytest.fixture
def make_raw_data_dir(tmp_path):
    """Factory for fresh data directories holding a copy of the fixture CSVs."""
    return lambda name: copy_raw_fixtures(tmp_path / name)


@pytest.fixture(scope="session")
def fixture_data(spark, tmp_path_factory) -> DataPaths:
    """The fixture CSVs run through prepare, examples and every feature snapshot."""
    paths = copy_raw_fixtures(tmp_path_factory.mktemp("fixture_data"))
    run_prepare(spark, paths.data_dir)
    run_examples(spark, paths.data_dir)
    run_features(spark, paths.data_dir)
    return paths
