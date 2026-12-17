from __future__ import annotations

from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry


def _entry(i: int, *tags: str) -> NeuronEntry:
    return NeuronEntry(
        NeuronId(i),
        f"ROI {i}",
        NeuronLocator("cellpose_roi", {"roi": i, "x": 1.5}),
        frozenset(tags),
    )


def test_range_registry_ids_labels_and_locators() -> None:
    registry = NeuronRegistry.range(3, "brian2")
    assert registry.ids() == (0, 1, 2)
    assert [e.label for e in registry] == ["N0", "N1", "N2"]
    assert registry.get(NeuronId(2)).locator.data["index"] == 2
    assert NeuronId(1) in registry and NeuronId(3) not in registry
    assert len(registry) == 3
