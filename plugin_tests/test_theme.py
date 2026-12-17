from __future__ import annotations

from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq.theme as theme


def _relative_luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(foreground: str, background: str) -> float:
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def theme_icon_options(manager, built: list[dict]) -> dict:
    """The options the manager renders an icon with."""
    import qtawesome as qta

    real = qta.icon

    def capture(*names, **options):
        built.append(options)
        return real(*names, **options)

    qta.icon = capture
    try:
        manager.icon("mdi6.redo")
    finally:
        qta.icon = real
    return built[-1]


def test_badges_over_the_plots_follow_the_theme(qtbot: QtBot) -> None:
    from neuroseq.qt_helpers import FloatingBadge

    host = QtWidgets.QWidget()
    qtbot.addWidget(host)
    badge = FloatingBadge(host)
    badge.set_badge("Brian2 model · simulated", "#1f77b4")
    for name in theme.THEMES:
        badge.set_theme(name)
        background, text = theme.badge_colors(name)
        assert background in badge.styleSheet() and text in badge.styleSheet()
    assert badge.text().endswith("Brian2 model · simulated")
