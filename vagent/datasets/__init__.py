from __future__ import annotations


def get_adapter(cfg: dict, run_cfg: dict):
    name = cfg["name"]
    if name == "mmlongbench_doc":
        from vagent.datasets.mmlongbench_doc import MMLongBenchDocAdapter as A
    elif name == "longdocurl":
        from vagent.datasets.longdocurl import LongDocURLAdapter as A
    elif name == "androtmem":
        from vagent.datasets.androtmem import AndroTMemAdapter as A
    elif name == "slidevqa":
        from vagent.datasets.slidevqa import SlideVQAAdapter as A
    elif name == "xldocbench":
        from vagent.datasets.xldocbench import XLDocBenchAdapter as A
    elif name == "canary":
        from vagent.datasets.canary import CanaryAdapter as A
    else:
        raise ValueError(f"unknown dataset {name}")
    return A(cfg, run_cfg)
