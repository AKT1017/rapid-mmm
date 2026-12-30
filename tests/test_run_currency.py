"""The currency of a report's and a dashboard's amounts (issue 144): the run
file's, else the one any of its models names. Two that differ stop, and when
none is named the amounts have no symbol. From 0.12.2 to 0.12.3 the report
read such a run as dollars, and it asked its first healthy model only."""

import json
import re
import shutil
from pathlib import Path

import pytest

for module in ("pandas", "reportlab"):
    pytest.importorskip(module)

from rapid_mmm import currencies, dashboard, i18n  # noqa: E402
from rapid_mmm.errors import UserValueError  # noqa: E402
from rapid_mmm.report import build_report, data  # noqa: E402
from rapid_mmm.report.model import texts  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
F_RUN = "report_2026-12-23.json"                       # hb, PyMC-Marketing and Meridian, all in CAD
D_RUN = DATA / "business_d" / "report.json"            # only its Meridian export names a currency, CAD
ADVICE = ('check which currency your data is in. If a model recorded the wrong one, correct "currency" in its fit config '
          "and export that model again with --config. It needs no new fit. If both are right, put the models in separate ")


def business_f(folder: Path, hb: str | None, pymc: str | None, meridian: str | None, **run) -> Path:
    """A copy of business F's run, its exports in these currencies (None: an
    export with no such key), without any file that holds the true returns."""
    there = Path(shutil.copytree(DATA / "business_f", folder / "business_f",
                                 ignore=lambda _, names: [n for n in names if "truth" in n.lower()]))
    for name, currency in (("hb_fit", hb), ("pymc_fit", pymc), ("meridian_fit", meridian)):
        path = there / name / "model_info.json"
        info = {**json.loads(path.read_text(encoding="utf-8")), "currency": currency}
        if currency is None:
            del info["currency"]
        path.write_text(json.dumps(info), encoding="utf-8")
    path = there / F_RUN
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **run}), encoding="utf-8")
    return path


def spaced(text) -> str:
    return str(text).replace("\u00a0", " ").replace("\u202f", " ")


def said(report) -> list[str]:
    """Every text of a report: on its slides, and written while they are drawn."""
    from rapid_mmm.report.draw import lay_out
    with report.language():
        drawn = [p["s"] for s in report.slides for p in lay_out(s) if p["t"] == "text"]
    return [spaced(x) for x in [*texts(report.slides), *drawn, *report.notes]]


# ------------------------------------------------------------------ the rule

@pytest.mark.parametrize("named, models, found", [
    ("", {"a": "", "b": ""}, ""),
    (None, {}, ""),
    ("", {"a": "", "b": "EUR"}, "EUR"),                # an export from before 0.12.4 beside a new one
    ("", {"a": "EUR", "b": ""}, "EUR"),
    ("", {"a": "cad", "b": "CAD", "c": None}, "CAD"),
    ("eur", {"a": "", "b": ""}, "EUR"),                # the run file's comes first
    ("GBP", {"a": "EUR", "b": ""}, "GBP"),
    ("", {"a": "$", "b": ""}, "$")])                   # shown as it was given
def test_a_run_has_one_currency_or_none(named, models, found):
    assert currencies.of_run(named, models) == found


@pytest.mark.parametrize("models, listed, end", [
    ({"hb_fit": "CAD", "pymc_fit": "EUR"}, "hb_fit recorded CAD and pymc_fit recorded EUR.", "If both are right, "),
    ({"hb": "CAD", "old": "", "pymc": "CAD", "robyn": "EUR"}, "hb and pymc recorded CAD, and robyn recorded EUR.",
     "If both are right, "),
    ({"hb": "CAD", "pymc": "EUR", "robyn": "GBP"}, "hb recorded CAD, pymc recorded EUR, and robyn recorded GBP.",
     "If they are all right, "),
    ({"hb": "$", "pymc": "CAD", "robyn": "EUR"}, 'hb recorded "$", pymc recorded CAD, and robyn recorded EUR.',
     "If they are all right, ")])
def test_two_currencies_stop_and_name_each_model(models, listed, end):
    for page, why in (("report", "the report adds up and compares their amounts, and it doesn't convert currencies."),
                      ("dashboard", "the dashboard compares their amounts, and it doesn't convert currencies.")):
        with pytest.raises(UserValueError) as e:
            currencies.of_run("USD", models, page)     # naming one in the run file converts nothing
        assert e.value.what == (f"the models {'in this run' if page == 'report' else 'on this page'} "
                                f"are in different currencies: {listed}")
        assert e.value.why == why
        assert e.value.next_step == ADVICE.replace("If both are right, ", end) + f"{page}s."


@pytest.mark.parametrize("models, listed, vague, fix", [
    ({"hb": "$", "pymc": "CAD"}, 'hb recorded "$" and pymc recorded CAD.', '"$" isn\'t a currency code',
     "in the fit config of hb, and export that model again with --config. It needs no new fit."),
    ({"hb": "$", "old": "$", "pymc": "CAD"}, 'hb and old recorded "$", and pymc recorded CAD.',
     '"$" isn\'t a currency code',
     "in the fit configs of hb and old, and export those models again with --config. They need no new fit."),
    ({"hb": "$", "pymc": "Euro"}, 'hb recorded "$" and pymc recorded "Euro".',
     '"$" and "Euro" aren\'t currency codes',
     "in the fit configs of hb and pymc, and export those models again with --config. They need no new fit.")])
def test_a_dollar_sign_beside_a_code_stops_without_calling_them_different(models, listed, vague, fix):
    """"$" is the sign of five currencies here, so it may be the same one."""
    for page, where in (("report", "in this run"), ("dashboard", "on this page")):
        with pytest.raises(UserValueError) as e:
            currencies.of_run("", models, page)
        assert e.value.what == f"the models {where} may be in different currencies: {listed}"
        assert e.value.why == (f"{vague}, so the {page} can't tell whether they are the same, "
                               "and it doesn't convert currencies.")
        assert e.value.next_step == (f'set "currency" to the three-letter code, such as USD, {fix} '
                                     f"If the currencies do differ, put the models in separate {page}s.")


# ---------------------------------------------------------------- the report

def test_an_export_with_no_currency_is_read_in_the_others(tmp_path):
    """The first model named none, so the report was in dollars."""
    old = build_report(business_f(tmp_path / "old", "", None, "EUR"))
    new = build_report(business_f(tmp_path / "new", "EUR", "EUR", "EUR"))
    assert old.meta["currency"] == "EUR"
    assert said(old) == said(new)
    assert not [x for x in said(old) if "$" in x or "dollar" in x.lower()]


def test_two_currencies_stop_the_report_before_anything_is_written(tmp_path, capsys):
    from rapid_mmm.report import cli
    run = business_f(tmp_path, "CAD", "", "EUR")
    before = sorted(p for p in tmp_path.rglob("*"))
    with pytest.raises(UserValueError) as e:
        cli.main([str(run), "--out", str(tmp_path / "out")])
    assert e.value.what == ("the models in this run are in different currencies: hb_fit recorded CAD and "
                            "meridian_fit recorded EUR.")
    assert sorted(p for p in tmp_path.rglob("*")) == before and capsys.readouterr().out == ""


def test_a_model_left_out_for_its_health_still_says_its_currency(tmp_path):
    """Its figures are never shown, but it was fitted on the same data."""
    def failed(run):
        path = run.parent / "meridian_fit" / "model_info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["health"] = {**info["health"], "max_r_hat": 1.4}
        path.write_text(json.dumps(info), encoding="utf-8")
        return run
    inp = data.load(failed(business_f(tmp_path / "a", "", "", "EUR", grades=None)))
    assert list(inp.left_out) == ["meridian_fit"] and inp.currency == "EUR"
    with pytest.raises(UserValueError, match="hb_fit recorded CAD and meridian_fit recorded EUR"):
        data.load(failed(business_f(tmp_path / "b", "CAD", "", "EUR", grades=None)))


def test_business_d_is_in_canadian_dollars():
    """Only its last model says so."""
    assert [m.results.currency for m in data.load(D_RUN).models.values()] == ["", "", "CAD"]
    assert data.load(D_RUN).currency == "CAD"


@pytest.fixture(scope="module")
def nameless(tmp_path_factory):
    """Business F's report when no model names a currency, by language."""
    run = business_f(tmp_path_factory.mktemp("nameless"), "", "", None)
    return {lang: build_report(run, lang) for lang in ("en", "fr")}


@pytest.mark.parametrize("lang, there, gone", [
    ("en", ["Media earned about 2.50–2.80 for every unit spent.", "Revenue per unit spent", "Next unit spent returns",
            "Amounts have no currency symbol because no model names its currency."],
     r"[$€£]|dollar|\bcents?\b|\bunit spent (?:spent|of)\b|\bCAD\b"),
    ("fr", ["Les médias ont rapporté environ 2,50–2,80 pour 1 unité dépensée.", "CA pour 1 unité dépensée",
            "1 unité de plus rapporte", "Les montants n'ont pas de symbole, car aucun modèle n'indique sa devise."],
     r"[$€£]|dollar|unité dépensée (?:dépensé|investi|de médias)\b|\bCAD\b")])
def test_without_a_currency_the_report_shows_no_symbol_and_says_why(nameless, lang, there, gone):
    every = said(nameless[lang])
    assert [x for x in every if re.search(gone, x)] == []
    assert [x for x in there if not any(x in y for y in every)] == []


def out_of_its_card(pieces) -> dict[str, float]:
    """Text that runs past the right edge of the smallest card it starts in, and by how much."""
    from rapid_mmm.report.layout import text_width
    cards = [r for r in pieces if r["t"] == "rect" and r["w"] > 40 and r["h"] > 14]
    out = {}
    for p in pieces:
        if p["t"] != "text" or p["anchor"] != "start":
            continue
        around = [r for r in cards if r["x"] <= p["x"] <= r["x"] + r["w"] and r["y"] <= p["y"] <= r["y"] + r["h"]]
        if around:
            card = min(around, key=lambda r: r["w"] * r["h"])
            past = p["x"] + text_width(p["s"], p["w"], p["size"], p["ls"]) - card["x"] - card["w"]
            if past > 1:
                out[p["s"]] = past
    return out


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_the_currency_changes_no_figure_and_no_layout(nameless, lang):
    """The same slides and chart data as in dollars, and text that stays on
    the slide and in its card wherever it did."""
    from test_languages import off_the_slide, raw
    from rapid_mmm.report.draw import lay_out

    def laid(deck):
        with deck.language():
            return [lay_out(s) for s in deck.slides]
    dollars = build_report(DATA / "business_f" / F_RUN, lang)
    assert len(dollars.slides) == len(nameless[lang].slides)
    for a, b, was, now in zip(dollars.slides, nameless[lang].slides, laid(dollars), laid(nameless[lang])):
        assert (a.kind, a.headline_rule, raw(a.data)) == (b.kind, b.headline_rule, raw(b.data))
        off_was, off_now = (off_the_slide([p for p in x if p["t"] == "text"]) for x in (was, now))
        assert len(off_now) <= len(off_was), (b.kind, off_now)
        assert len(out_of_its_card(now)) <= len(out_of_its_card(was)), (b.kind, out_of_its_card(now))


def test_the_card_check_can_fail():
    card = {"t": "rect", "x": 100, "y": 100, "w": 200, "h": 60}
    line = {"t": "text", "s": "le seuil de rentabilité est de 2,50 pour 1 unité dépensée", "w": "r", "size": 11, "ls": 0,
            "x": 110, "y": 130, "anchor": "start"}
    assert list(out_of_its_card([card, line])) == [line["s"]] and not out_of_its_card([card, {**line, "s": "le seuil"}])


@pytest.mark.parametrize("code, headline, next_one", [
    ("CAD", "The next dollar of paid search still returns about $2.70", "Next $1 returns"),
    ("EUR", "The next €1 spent on paid search still returns about €2.70", "Next €1 returns"),
    ("GBP", "The next £1 spent on paid search still returns about £2.70", "Next £1 returns"),
    ("SEK", "The next SEK 1 spent on paid search still returns about SEK 2.70", "Next SEK 1 returns")])
def test_the_next_one_is_a_dollar_only_in_dollars(tmp_path, code, headline, next_one):
    every = said(build_report(business_f(tmp_path, code, code, code)))
    assert any(headline in x for x in every) and next_one in every
    assert any("dollar" in x for x in every) == (code == "CAD")


# ------------------------------------------------------------- the dashboard

def page_of(run: Path) -> dict:
    r = dashboard.load_run(run)
    return dashboard.build_payload(r.models, r.labels, r)


def test_the_dashboard_reads_a_model_with_no_currency_in_the_others(tmp_path):
    old = page_of(business_f(tmp_path / "old", "", None, "EUR"))
    new = page_of(business_f(tmp_path / "new", "EUR", "EUR", "EUR"))
    assert {m: p["summary"]["currency"] for m, p in old["per_model"].items()} == dict.fromkeys(old["per_model"], "EUR")
    assert old == new                                  # no warning on two currencies, and one answer on budgets


def test_two_currencies_stop_the_dashboard_with_or_without_a_run_file(tmp_path):
    run = business_f(tmp_path, "CAD", "", "EUR")
    listed = "the models on this page are in different currencies: hb_fit recorded CAD and meridian_fit recorded EUR."
    out = tmp_path / "out"
    (run.parent / "models.json").write_text(json.dumps({m: m for m in ("hb_fit", "pymc_fit", "meridian_fit")}),
                                            encoding="utf-8")
    for given in ({"source": None, "run": run}, {"source": str(run.parent)}):
        with pytest.raises(UserValueError) as e:
            dashboard.build(**given, out_dir=out)
        assert e.value.what == listed and not out.exists()


def test_the_dashboard_takes_the_run_files_currency_too(tmp_path):
    page = page_of(business_f(tmp_path, "", "", "", currency="GBP"))
    assert {p["summary"]["currency"] for p in page["per_model"].values()} == {"GBP"}
    assert all("£" in x for x in page["takeaways"]["overview"].values())


def test_with_no_currency_the_dashboard_shows_none(tmp_path):
    page = page_of(business_f(tmp_path, "", "", ""))
    with i18n.use("en"):
        assert not [x for x in page["takeaways"]["overview"].values() if re.search(r"[$€£]|CAD", x)]
