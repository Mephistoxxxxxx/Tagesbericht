"""Daily forex report workflow.

Researches analyst forecasts for a fixed set of currency pairs on the web,
fetches daily OHLC price history and delivers a report with price targets and
charts as a Mistral Studio assistant output (markdown summary plus an HTML
canvas with one chart per pair).
"""

from __future__ import annotations

import asyncio
import html as html_module
import json
from datetime import datetime, timedelta
from typing import Any

from mistralai.workflows import RateLimit, activity, workflow
from mistralai.workflows.plugins.mistralai import (
    CanvasPayload,
    CanvasResource,
    ChatAssistantWorkflowOutput,
    ResourceOutput,
    TextOutput,
)
from pydantic import BaseModel, Field

PAIRS: tuple[str, ...] = (
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "NZDUSD",
    "USDCAD",
    "EURGBP",
    "EURJPY",
    "NZDCAD",
    "EURAUD",
    "EURNZD",
    "EURCAD",
    "AUDJPY",
    "AUDNZD",
    "AUDUSD",
    "EURCHF",
    "GBPJPY",
)

REPORT_MODEL = "mistral-medium-latest"


class Candle(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float


class AnalystForecast(BaseModel):
    source: str = ""
    timeframe: str = ""
    direction: str = ""
    price_target: float | None = None
    summary: str = ""


class PairAnalysis(BaseModel):
    pair: str
    direction_today: str = "neutral"
    today_outlook: str = ""
    weekly_outlook: str = ""
    monthly_outlook: str = ""
    forecasts: list[AnalystForecast] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class PairLevels(BaseModel):
    last_close: float | None = None
    sma20: float | None = None
    sma50: float | None = None
    high20: float | None = None
    low20: float | None = None
    atr14: float | None = None


class PairReport(BaseModel):
    pair: str
    analysis: PairAnalysis
    candles: list[Candle] = Field(default_factory=list)
    levels: PairLevels = Field(default_factory=PairLevels)


class ForexReportInput(BaseModel):
    pairs: list[str] | None = None


RESEARCH_SYSTEM_PROMPT = (
    "Du bist ein Devisenmarkt-Rechercheur. Nutze die Websuche, um aktuelle "
    "professionelle Analystenprognosen fuer das angegebene Waehrungspaar zu finden "
    "(z. B. FXStreet, DailyFX, Investing.com, Bankenresearch, TradingView-Ideen). "
    "Suche nach: Prognose fuer HEUTE, fuer die kommende WOCHE und fuer 2-4 WOCHEN, "
    "jeweils mit konkreten Kurszielen, wenn angegeben. Antworte AUSSCHLIESSLICH mit "
    "einem JSON-Objekt, kein Markdown, kein sonstiger Text, nach exakt diesem Schema: "
    '{"pair": "...", "direction_today": "bullish|bearish|neutral", '
    '"today_outlook": "...", "weekly_outlook": "...", "monthly_outlook": "...", '
    '"forecasts": [{"source": "...", "timeframe": "heute|woche|2-4 wochen", '
    '"direction": "...", "price_target": 1.2345 oder null, "summary": "..."}], '
    '"sources": ["url1", "url2"]}. '
    "Wenn du fuer ein Zeitfenster keine belastbare Prognose findest, lass das Feld "
    "kurz und ehrlich leer. Nutze immer echte gefundene Quellen, erfinde nichts."
)


@activity(
    start_to_close_timeout=timedelta(seconds=300),
    rate_limit=RateLimit(time_window_in_sec=60, max_execution=20, key="forex-research"),
)
async def research_pair(pair: str, today: str) -> PairAnalysis:
    from mistralai.workflows.plugins.mistralai import (
        ChatCompletionRequest,
        SystemMessage,
        UserMessage,
        mistralai_chat_complete,
    )

    request = ChatCompletionRequest(
        model=REPORT_MODEL,
        messages=[
            SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
            UserMessage(
                content=(
                    f"Waehrungspaar: {pair}. Heutiges Datum: {today}. "
                    "Recherchiere im Web aktuelle Analystenprognosen mit Kurszielen "
                    "und antworte nur mit dem geforderten JSON."
                )
            ),
        ],
        tools=[{"type": "web_search"}],
        temperature=0.2,
    )
    result = await mistralai_chat_complete(request)
    content = result.choices[0].message.content or "{}"
    data = _extract_json(content)
    data["pair"] = pair
    return PairAnalysis.model_validate(data)


@activity(start_to_close_timeout=timedelta(seconds=60))
async def fetch_price_history(pair: str) -> list[Candle]:
    import httpx

    symbol = pair.lower()
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        lines = response.text.strip().splitlines()

    candles: list[Candle] = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            candles.append(
                Candle(
                    date=parts[0],
                    open=float(parts[1]),
                    high=float(parts[2]),
                    low=float(parts[3]),
                    close=float(parts[4]),
                )
            )
        except ValueError:
            continue
    return candles[-140:]


@activity(start_to_close_timeout=timedelta(seconds=180))
async def render_charts(reports: list[PairReport]) -> dict[str, str]:
    return await asyncio.to_thread(_render_charts_blocking, reports)


@workflow.define(name="forex_daily_report")
class ForexDailyReport:
    @workflow.entrypoint
    async def run(self, data: ForexReportInput) -> ChatAssistantWorkflowOutput:
        now = workflow.now()
        report_date = now.strftime("%Y-%m-%d")
        pairs = [p.upper() for p in (data.pairs or list(PAIRS))]

        analyses = await asyncio.gather(
            *(research_pair(pair, report_date) for pair in pairs),
            return_exceptions=True,
        )
        failed_pairs: list[str] = []
        reports: list[PairReport] = []
        for pair, analysis in zip(pairs, analyses, strict=True):
            if isinstance(analysis, BaseException):
                failed_pairs.append(pair)
                continue
            try:
                candles = await fetch_price_history(pair)
            except Exception:  # noqa: BLE001 - a missing history must not fail the whole report
                candles = []
            reports.append(
                PairReport(
                    pair=pair,
                    analysis=analysis,
                    candles=candles,
                    levels=_compute_levels(candles),
                )
            )

        charts = await render_charts(reports)

        summary = _build_markdown_summary(reports, report_date, failed_pairs)
        detail_html = _build_detail_html(reports, report_date, charts)
        structured = {
            "report_date": report_date,
            "failed_pairs": failed_pairs,
            "pairs": [report.model_dump() for report in reports],
        }
        return ChatAssistantWorkflowOutput(
            content=[
                TextOutput(text=summary),
                ResourceOutput(
                    resource=CanvasResource(
                        canvas=CanvasPayload(
                            type="text/html",
                            title=f"Forex-Report {report_date}",
                            content=detail_html,
                        )
                    )
                ),
            ],
            structuredContent=structured,
        )


def _extract_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```", 1)[1]
        text = text.removeprefix("json")
        text = text.split("```", 1)[0]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in model response")

    return json.loads(text[start : end + 1])


def _compute_levels(candles: list[Candle]) -> PairLevels:
    if not candles:
        return PairLevels()
    closes = [c.close for c in candles]
    highs = [c.high for c in candles[-20:]]
    lows = [c.low for c in candles[-20:]]
    trs: list[float] = []
    for prev, cur in zip(candles[-15:], candles[-14:], strict=False):
        trs.append(
            max(
                cur.high - cur.low,
                abs(cur.high - prev.close),
                abs(cur.low - prev.close),
            )
        )
    atr = sum(trs) / len(trs) if trs else None

    def sma(values: list[float], n: int) -> float | None:
        if len(values) < n:
            return None
        return sum(values[-n:]) / n

    return PairLevels(
        last_close=closes[-1],
        sma20=sma(closes, 20),
        sma50=sma(closes, 50),
        high20=max(highs) if highs else None,
        low20=min(lows) if lows else None,
        atr14=atr,
    )


def _render_charts_blocking(reports: list[PairReport]) -> dict[str, str]:
    charts: dict[str, str] = {}
    for report in reports:
        if len(report.candles) >= 5:
            svg = _render_chart_svg(report)
            if svg is not None:
                charts[report.pair] = svg
    return charts


def _render_chart_svg(report: PairReport) -> str | None:
    import io

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.dates as mdates
    from matplotlib import pyplot as plt

    candles = report.candles[-90:]
    if len(candles) < 5:
        return None
    dates = [datetime.strptime(c.date, "%Y-%m-%d") for c in candles]
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes = [c.close for c in candles]

    fig, ax = plt.subplots(figsize=(9, 4), dpi=100)
    for i, candle in enumerate(candles):
        color = "#1a7f37" if candle.close >= candle.open else "#c62828"
        x = mdates.date2num(dates[i])
        ax.vlines(x, candle.low, candle.high, color=color, linewidth=0.8)
        ax.add_patch(
            plt.Rectangle(
                (x - 0.35, min(candle.open, candle.close)),
                0.7,
                max(abs(candle.close - candle.open), 1e-9),
                facecolor=color,
                edgecolor=color,
                linewidth=0.4,
            )
        )
    ax.plot(
        dates, _sma_series(closes, 20), color="#1565c0", linewidth=1.1, label="SMA20"
    )

    targets = sorted(
        {
            f.price_target
            for f in report.analysis.forecasts
            if f.price_target is not None
            and min(lows) * 0.8 <= f.price_target <= max(highs) * 1.2
        }
    )
    for target in targets:
        ax.axhline(
            target,
            color="#ef6c00",
            linestyle="--",
            linewidth=1,
            label=f"Ziel {target:.5f}",
        )

    ax.set_title(
        f"{report.pair} - taeglich (letzte {len(candles)} Handelstage)", fontsize=10
    )
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.tick_params(labelsize=7)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    svg = buffer.getvalue().decode("utf-8")
    return svg[svg.index("<svg") :].strip()


def _sma_series(values: list[float], n: int) -> list[float | None]:
    result: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < n:
            result.append(None)
        else:
            result.append(sum(values[i + 1 - n : i + 1]) / n)
    return result


def _fmt(value: float | None, digits: int = 5) -> str:
    return f"{value:.{digits}f}" if value is not None else "-"


def _direction_badge(direction: str) -> str:
    color = {"bullish": "#1a7f37", "bearish": "#c62828"}.get(
        direction.lower(), "#616161"
    )
    return (
        f'<span style="background:{color};color:#fff;padding:2px 8px;'
        f'border-radius:10px;font-size:12px">{html_module.escape(direction.upper())}</span>'
    )


def _build_markdown_summary(
    reports: list[PairReport], report_date: str, failed_pairs: list[str]
) -> str:
    lines = [f"# Forex-Tagesbericht {report_date}", ""]
    if failed_pairs:
        lines.append(f"_Recherche fehlgeschlagen fuer: {', '.join(failed_pairs)}_")
        lines.append("")
    lines.append("| Paar | Heute | Woche | 2-4 Wochen | Kursziele |")
    lines.append("|---|---|---|---|---|")
    for report in reports:
        a = report.analysis
        targets = ", ".join(
            f"{f.price_target:.5f} ({f.timeframe})"
            for f in a.forecasts
            if f.price_target is not None
        )
        lines.append(
            f"| **{a.pair}** | {a.direction_today or '-'} | {(a.weekly_outlook or '-')[:80]} "
            f"| {(a.monthly_outlook or '-')[:80]} | {targets or '-'} |"
        )
    lines += [
        "",
        (
            "Details, Charts und Quellen: siehe beigefuegten Bericht (Canvas). "
            "Kursziele stammen von den im Detailbericht verlinkten Analystenquellen; "
            "technische Levels sind aus taeglichen Schlusskursen berechnet. Keine Anlageberatung."
        ),
    ]
    return "\n".join(lines)


def _build_detail_html(
    reports: list[PairReport], report_date: str, charts: dict[str, str]
) -> str:
    sections: list[str] = []
    for report in reports:
        a = report.analysis
        targets = [
            f"<li>{html_module.escape(f.source)} ({html_module.escape(f.timeframe)}): "
            f"{_fmt(f.price_target)} - {html_module.escape(f.summary)}</li>"
            for f in a.forecasts
        ]
        sources = [
            f'<a href="{html_module.escape(s)}">{html_module.escape(s)}</a>'
            for s in a.sources[:5]
        ]
        chart = charts.get(a.pair, "<p><i>Keine Kursdaten verfuegbar.</i></p>")
        sections.append(
            f"""
            <section style="margin-bottom:28px">
              <h3 style="margin-bottom:4px">{a.pair} {_direction_badge(a.direction_today)}</h3>
              <p><b>Heute:</b> {html_module.escape(a.today_outlook) or "-"}</p>
              <p><b>Woche:</b> {html_module.escape(a.weekly_outlook) or "-"}</p>
              <p><b>2-4 Wochen:</b> {html_module.escape(a.monthly_outlook) or "-"}</p>
              <p><b>Kursziele der Analysten:</b></p>
              <ul>{"".join(targets) or "<li>-</li>"}</ul>
              <p><b>Technisch:</b> Close {_fmt(report.levels.last_close)} |
                 SMA20 {_fmt(report.levels.sma20)} | SMA50 {_fmt(report.levels.sma50)} |
                 Hoch20 {_fmt(report.levels.high20)} | Tief20 {_fmt(report.levels.low20)}</p>
              <p style="font-size:12px"><b>Quellen:</b> {" &middot; ".join(sources) or "-"}</p>
              <div style="max-width:900px">{chart}</div>
            </section>
            """
        )

    return f"""
    <html>
      <body style="font-family:Arial,sans-serif;color:#222">
        <h2>Forex-Tagesbericht {report_date}</h2>
        <p>Recherchierte Analystenprognosen fuer {len(reports)} Waehrungspaare.
        Keine Anlageberatung.</p>
        {"".join(sections)}
      </body>
    </html>
    """
