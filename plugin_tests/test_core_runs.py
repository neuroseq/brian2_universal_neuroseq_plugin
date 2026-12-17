from __future__ import annotations

import json

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.runs import RunProvenance


def test_provenance_round_trip() -> None:
    provenance = RunProvenance(
        "r",
        "n",
        "Net",
        "brian2",
        "1",
        ExecutionMode.DIRECT,
        ("s",),
        "h",
        (0.0, 0.2),
        "2026-12-01T00:00:00Z",
        None,
        ("x",),
        1e-3,
    )
    assert (
        RunProvenance.from_dict(json.loads(json.dumps(provenance.to_dict())))
        == provenance
    )
