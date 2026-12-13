"""Unit tests for the forex daily report helpers (no network, no API key)."""

import pytest
from worker.workflows.forex_report import (
    AnalystForecast,
    Candle,
    PairAnalysis,
    PairReport,
    _build_detail_html,
    _build_markdown_summary,
    _compute_levels,
    _extract_json,
    _render_chart_svg,
    _sma_series,
)


def _candles(n: int = 60) -> list[Candle]:
    candles = []
    price = 1.1000
    for i in range(n):
        date = f"2026-0{1 + i // 28}-{(i % 28) + 1:02d}"
        candles.append(
            Candle(
                date=date,
                open=price,
                high=price + 0.002,
                low=price - 0.002,
                close=price + 0.0005,
            )
        )
        price += 0.0005
    return candles


def _report(pair: str = "EURUSD", candles: list[Candle] | None = None) -> PairReport:
    analysis = PairAnalysis(
        pair=pair,
        direction_today="bearish",
        today_outlook="Abwaertsdruck",
        weekly_outlook="Weiter schwach",
        monthly_outlook="Erholung moeglich",
        forecasts=[
            AnalystForecast(
                source="FXStreet",
                timeframe="woche",
                direction="bearish",
                price_target=1.0950,
                summary="Testprognose",
            )
        ],
        sources=["https://www.fxstreet.com/analysis/test"],
    )
    return PairReport(pair=pair, analysis=analysis, candles=candles or _candles())


def test_extract_json_plain() -> None:
    data = _extract_json('{"pair": "EURUSD", "direction_today": "bullish"}')
    assert data["pair"] == "EURUSD"


def test_extract_json_in_prose_and_fences() -> None:
    text = 'Hier ist die Analyse:\n```json\n{"pair": "USDJPY"}\n```\nViel Erfolg.'
    assert _extract_json(text)["pair"] == "USDJPY"


def test_extract_json_raises_without_object() -> None:
    with pytest.raises(ValueError, match="no JSON object"):
        _extract_json("kein json hier")


def test_compute_levels() -> None:
    candles = _candles()
    levels = _compute_levels(candles)
    assert levels.last_close == candles[-1].close
    assert levels.sma20 is not None
    assert levels.sma50 is not None
    assert levels.high20 >= levels.low20
    assert levels.atr14 is not None


def test_compute_levels_empty() -> None:
    levels = _compute_levels([])
    assert levels.last_close is None
    assert levels.atr14 is None


def test_sma_series_warmup() -> None:
    values = _sma_series([1.0, 2.0, 3.0, 4.0], 2)
    assert values == [None, 1.5, 2.5, 3.5]


def test_markdown_summary() -> None:
    text = _build_markdown_summary([_report()], "2026-02-05", ["GBPJPY"])
    assert "# Forex-Tagesbericht 2026-02-05" in text
    assert "**EURUSD**" in text
    assert "1.09500 (woche)" in text
    assert "GBPJPY" in text


def test_detail_html_contains_chart_and_sources() -> None:
    html = _build_detail_html([_report()], "2026-02-05", {"EURUSD": "<svg>chart</svg>"})
    assert "EURUSD" in html
    assert "BEARISH" in html
    assert "1.09500" in html
    assert "fxstreet.com" in html
    assert "<svg>chart</svg>" in html


def test_detail_html_placeholder_without_chart() -> None:
    html = _build_detail_html([_report()], "2026-02-05", {})
    assert "Keine Kursdaten verfuegbar" in html


def test_chart_svg_rendered() -> None:
    svg = _render_chart_svg(_report())
    assert svg is not None
    assert svg.startswith("<svg")
    assert "Ziel 1.09500" in svg


def test_chart_skipped_on_short_history() -> None:
    assert _render_chart_svg(_report(candles=_candles(3))) is None
