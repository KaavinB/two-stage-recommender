"""SparkSession factory that guarantees a JVM compatible with PySpark 3.5."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from pyspark.sql import SparkSession

# PySpark 3.5 does not start on Java 22+.
FIRST_UNSUPPORTED_JAVA = 22
FALLBACK_JAVA_HOMES: tuple[str, ...] = (
    "/Library/Java/JavaVirtualMachines/amazon-corretto-11.jdk/Contents/Home",
)


def java_major_version(java_home: str | Path) -> int | None:
    """Return the major version of ``<java_home>/bin/java``, or None if it cannot be run."""
    java_bin = Path(java_home) / "bin" / "java"
    try:
        result = subprocess.run(
            [str(java_bin), "-version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r'version "(\d+)(?:\.(\d+))?', result.stderr + result.stdout)
    if match is None:
        return None
    major = int(match.group(1))
    if major == 1 and match.group(2) is not None:  # legacy "1.8.0_x" scheme
        major = int(match.group(2))
    return major


def ensure_compatible_java_home() -> str | None:
    """Make ``JAVA_HOME`` point at a JDK PySpark 3.5 can use and return it.

    A ``JAVA_HOME`` that is already compatible (e.g. Java 11/17 provided by CI) is kept.
    Otherwise the first installed ``FALLBACK_JAVA_HOMES`` entry is used. Returns None when
    ``JAVA_HOME`` is unset and no fallback exists, leaving Spark to use ``java`` on ``PATH``.
    """
    current = os.environ.get("JAVA_HOME")
    if current:
        version = java_major_version(current)
        if version is not None and version < FIRST_UNSUPPORTED_JAVA:
            return current
    fallback = next(
        (home for home in FALLBACK_JAVA_HOMES if (Path(home) / "bin" / "java").is_file()), None
    )
    if fallback is not None:
        os.environ["JAVA_HOME"] = fallback
        return fallback
    if current:
        raise RuntimeError(
            f"JAVA_HOME={current} is not a JDK older than Java {FIRST_UNSUPPORTED_JAVA}, which "
            "PySpark 3.5 requires; point JAVA_HOME at a Java 11 or 17 JDK"
        )
    return None


def create_spark_session(
    app_name: str,
    driver_memory: str = "10g",
    shuffle_partitions: int = 32,
    master: str = "local[*]",
) -> SparkSession:
    ensure_compatible_java_home()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
