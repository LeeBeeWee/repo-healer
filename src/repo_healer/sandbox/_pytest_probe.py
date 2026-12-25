"""Standalone pytest probe shared by the repair graph and the independent judge."""

import json
import os
import sys
from pathlib import Path

import pytest


class Probe:
    def __init__(self, ids):
        # With no selection, retain full node IDs, including class and parameter IDs.
        self.ids = None if ids is None else set(ids)
        self.nodes = {}
        self.results = {}

    def pytest_collection_modifyitems(self, config, items):
        keep, drop = [], []
        seen = set()
        for item in items:
            path, sep, test = item.nodeid.partition("::")
            node = path.replace(os.sep, "/") + sep + test
            key = node if self.ids is None or node in self.ids else item.name
            if self.ids is not None and key not in self.ids:
                drop.append(item)
                continue
            if key in seen:
                self.results[key] = "ambiguous"
            seen.add(key)
            self.nodes[item.nodeid] = key
            keep.append(item)
        items[:] = keep
        config.hook.pytest_deselected(items=drop)

    def pytest_runtest_logreport(self, report):
        key = self.nodes.get(report.nodeid)
        if not key or self.results.get(key) == "ambiguous":
            return
        if report.skipped or hasattr(report, "wasxfail"):
            self.results[key] = "skipped"
        elif report.when != "call":
            if report.failed:
                self.results[key] = "error"
        elif key in self.results:
            self.results[key] = "ambiguous"
        else:
            self.results[key] = report.outcome


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    request = json.loads((root / ".rh_input.json").read_text(encoding="utf-8"))
    probe = Probe(request["ids"])
    args = ["-q", "--color=no", *sys.argv[1:]]
    code = pytest.main(args + request["files"], plugins=[probe])
    (root / ".rh_result.json").write_text(json.dumps(probe.results), encoding="utf-8")
    sys.exit(int(code))
