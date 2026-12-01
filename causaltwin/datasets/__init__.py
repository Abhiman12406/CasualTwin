"""Benchmark dataset connectors and custom ingestion loaders for CausalTwin."""

from causaltwin.datasets.loaders import (
    CMAPSS_SENSOR_COUNT,
    SWAT_ALL_TAGS,
    SWAT_STAGE_TAGS,
    TEP_XMEAS_COUNT,
    TEP_XMV_COUNT,
    LoadedDataset,
    get_dataset_catalog,
    load_cmapss_dataset,
    load_custom_csv,
    load_custom_dataframe,
    load_custom_json,
    load_dataset,
    load_swat_dataset,
    load_tep_dataset,
)

__all__ = [
    "CMAPSS_SENSOR_COUNT",
    "SWAT_ALL_TAGS",
    "SWAT_STAGE_TAGS",
    "TEP_XMEAS_COUNT",
    "TEP_XMV_COUNT",
    "LoadedDataset",
    "get_dataset_catalog",
    "load_cmapss_dataset",
    "load_custom_csv",
    "load_custom_dataframe",
    "load_custom_json",
    "load_dataset",
    "load_swat_dataset",
    "load_tep_dataset",
]
