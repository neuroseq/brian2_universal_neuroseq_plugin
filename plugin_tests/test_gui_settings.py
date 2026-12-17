from __future__ import annotations

import json
from pathlib import Path

from neuroseq.gui_settings import GuiSettings


def _resolved(path: str) -> str:
    """Match GuiSettings.add_recent_project's own Path(...).resolve() call,
    so these assertions hold on platforms where /tmp is itself a symlink
    (e.g. macOS, where it resolves to /private/tmp)."""
    return str(Path(path).resolve())


def test_substrate_settings_round_trip_and_are_applied(tmp_config_dir) -> None:
    import brian2 as b2

    settings = GuiSettings()
    assert settings.plugin_settings_of("brian2") == {"codegen_target": "numpy"}
    settings.set_plugin_settings("brian2", {"codegen_target": "cython"})
    assert b2.prefs.codegen.target == "cython"
    settings.set_plugin_settings("chip", {"speedup": 10, "api_token": "x"})
    loaded = GuiSettings()
    assert loaded.plugin_settings_of("brian2") == {"codegen_target": "cython"}
    assert loaded.plugin_settings_of("chip") == {"speedup": 10}
    loaded.set_plugin_settings("brian2", {"codegen_target": "numpy"})
    assert b2.prefs.codegen.target == "numpy"


def test_substrate_adapters_clean_their_settings(tmp_config_dir) -> None:
    config = Path(tmp_config_dir) / "config.json"
    config.write_text(
        json.dumps({"plugin_settings": {"brian2": {"codegen_target": "bogus"}}})
    )
    assert GuiSettings().plugin_settings_of("brian2") == {"codegen_target": "numpy"}


def test_settings_of_older_config_files_are_moved_per_substrate(
    tmp_config_dir,
) -> None:
    config = Path(tmp_config_dir) / "config.json"
    config.write_text(
        json.dumps(
            {
                "brian2_backend": "cython",
            }
        )
    )
    settings = GuiSettings()
    assert settings.plugin_settings_of("brian2") == {"codegen_target": "cython"}
    settings.set_plugin_settings("brian2", {"codegen_target": "numpy"})
