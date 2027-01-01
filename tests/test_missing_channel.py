"""A channel that one model of a run was fitted without (issue 141), and a
spend column that the config or the weekly data lacks.

Business F's Meridian export with TV taken out stands for a model fitted
without the largest budget. Every other result stays as it was, so what
changes in the report comes from how it adds up. TV's effect moves into that
model's base sales, where a fit without TV could put it.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from copy import deepcopy
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")

from dashboard_helpers import node, read_page  # noqa: E402, F401  (node is a fixture)
from rapid_mmm import compare, dashboard, grade_limits, grades, grading, i18n  # noqa: E402
from rapid_mmm.errors import UserValueError  # noqa: E402
from rapid_mmm.report import appendix, business, fmt, next_test  # noqa: E402
from rapid_mmm.report import data as report_data  # noqa: E402
from rapid_mmm.report.data import load, model_stats  # noqa: E402
from rapid_mmm.report.model import texts  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
F_RUN = DATA / "business_f" / "report_2026-12-23.json"          # hb, PyMC-Marketing and Meridian
E_RUN = DATA / "business_e" / "report.json"
B = DATA / "hb"                                                 # hb with one spend column per creative

loaded = cache(load)


# ------------------------------------------------------- made-up exports

def _csvs(folder: Path):
    for path in folder.glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and "channel" in rows[0]:
            yield path, rows


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _without(o, channel: str):
    if isinstance(o, dict):
        return {k: _without(v, channel) for k, v in o.items() if k != channel}
    if isinstance(o, list):
        return [_without(v, channel) for v in o
                if v != channel and not (isinstance(v, dict) and v.get("channel") == channel)]
    return o


def take_out(folder: Path, channel: str) -> None:
    """The export as if the model had no such channel."""
    info = json.loads((folder / "model_info.json").read_text(encoding="utf-8"))
    for path, rows in _csvs(folder):
        if path.name == "channel_summary.csv":
            for r in rows:
                if r["channel"] == channel:
                    at = info["geos"][r["geo"]] if r.get("geo") else info
                    at["baseline_outcome"] += float(r["incremental_outcome"])
        _write(path, [r for r in rows if r["channel"] != channel])
    (folder / "model_info.json").write_text(json.dumps(_without(info, channel)), encoding="utf-8")


def split(folder: Path, channel: str, into: list[str]) -> None:
    """The export with ``channel`` under the names in ``into`` instead, each
    with an equal part of its spend and return."""
    parts = {"spend", "incremental_outcome", "incremental_outcome_lower", "incremental_outcome_upper"}
    for path, rows in _csvs(folder):
        out = []
        for r in rows:
            out += ([{**r, "channel": name, **{k: str(float(r[k]) / len(into)) for k in parts & r.keys() if r[k]}}
                     for name in into] if r["channel"] == channel else [r])
        _write(path, out)


def copied(tmp_path: Path) -> Path:
    """Business F's folder, without any file that holds the true returns."""
    return Path(shutil.copytree(DATA / "business_f", tmp_path / "business_f",
                                ignore=lambda _, names: [n for n in names if "truth" in n.lower()]))


@pytest.fixture(scope="module")
def no_tv(tmp_path_factory):
    """Business F's run, its Meridian export without TV."""
    d = copied(tmp_path_factory.mktemp("no_tv"))
    take_out(d / "meridian_fit", "tv")
    return d / F_RUN.name


@pytest.fixture(scope="module")
def deck(no_tv):
    """{language: (facts, slides, build notes)}."""
    out = {}
    for lang in ("en", "fr"):
        inp = load(no_tv)
        with i18n.use(lang, inp.currency):
            slides, notes = business.build(inp)
        out[lang] = (business.Facts(inp), slides, notes)
    return out


def spaced(text) -> str:
    """The text with ordinary spaces, for the French with its unbreakable ones."""
    return str(text).replace("\u00a0", " ").replace("\u202f", " ")


def said(slides, *kinds) -> set[str]:
    return {spaced(x) for s in slides if s.kind in kinds for x in [s.headline, *texts(s)]}


# ------------------------------------------------------------- the spend

def test_spend_shares_and_counts_include_the_channel(deck):
    f, full = deck["en"][0], business.Facts(loaded(F_RUN))
    assert not full.missing and list(f.missing) == ["tv"]
    assert (f.total_spend, f.spend, f.share) == (full.total_spend, full.spend, full.share)
    assert f.every == full.channels and f.largest() == "tv"


def test_the_spend_slides_show_what_they_show_with_tv_in_every_model(deck):
    slides = deck["en"][1]
    whole, _ = business.build(load(F_RUN))
    for kind in ("cover", "investment"):
        (a,), (b,) = ([s for s in d if s.kind == kind] for d in (slides, whole))
        for s in (a, b):        # the cover also counts the graded channels
            s.data.pop("subtitle", None)
        assert json.dumps(a.data, default=str) == json.dumps(b.data, default=str), kind


def test_the_calendar_and_the_channels_that_move_together_include_it():
    f, full = (business.Facts(x) for x in (left_without(E_RUN, meridian="olv"), loaded(E_RUN)))
    assert list(f.missing) == ["olv"]
    assert appendix.calendar(f).data == appendix.calendar(full).data
    assert set(business._correlated_group(f)) == {"streaming_video", "tv", "olv"}


# ----------------------------------------------- returns and scenarios

def test_totals_come_only_from_the_models_with_every_channel(deck):
    f, full = deck["en"][0], loaded(F_RUN)
    whole = [m for m in full.models.values() if m.engine != "meridian"]
    assert [m.engine for m in f.whole] == [m.engine for m in whole] and len(whole) == 2
    assert f.total_roi() == [m.roi for m in whole]
    assert f.total_share() == pytest.approx([m.incremental / m.results.total_outcome for m in whole])


def test_the_summary_gives_the_revenue_of_the_models_with_every_channel(deck):
    f, slides, _ = deck["en"]
    (s,) = [s for s in slides if s.kind == "exec"]
    whole = [m.incremental for m in loaded(F_RUN).models.values() if m.engine != "meridian"]
    every = [m.incremental for m in f.models]
    with i18n.use("en", f.inp.currency):
        want, wrong = (fmt.money_range(min(v), max(v)) for v in (whole, every))
    assert s.data["kpis"][0]["value"] == want != wrong


def test_profit_is_judged_on_the_models_with_every_channel():
    """Without the two channels that return least, Meridian's total is above
    breakeven. It doesn't count: the other two are below."""
    f = business.Facts(left_without(F_RUN, meridian="olv social"))
    (meridian,) = [m for m in f.models if m not in f.whole]
    assert meridian.roi > f.be > max(f.total_roi())
    assert any("Of the two models that include every channel, neither sits above it." in x
               for x in texts(business.questions(f)))


def test_a_model_without_the_channel_has_no_say_on_the_ranges():
    inp = left_without(F_RUN, meridian="tv")
    (m,) = [m for m in inp.models.values() if m.engine == "meridian"]
    m.roi, m.roi_ci = -1.0, None
    f = business.Facts(inp)
    assert f.point_only() == [] and f.all_above(0)


def test_the_charts_of_totals_name_the_models_they_show():
    """hb comes first in the run, and lacks TV here."""
    f = business.Facts(left_without(F_RUN, hb="tv"))
    assert [m["name"] for m in appendix.breakdown(f).data["models"]] == ["PyMC-Marketing", "Meridian"]


def test_a_funnel_stage_with_the_channel_in_it_has_no_return():
    slide = appendix.funnel_view(business.Facts(left_without(E_RUN, meridian="crm")))
    assert [p["big"] == "–" for p in slide.data["panels"]] == [False, False, True]
    assert slide.headline == "CRM isn't in the returns here: Meridian doesn't include it."


def test_the_data_checks_come_from_any_model_that_has_the_channel():
    """Grades made from these exports have no TV under Meridian."""
    inp = left_without(F_RUN, meridian="tv")
    inp.grades = deepcopy(inp.grades)
    assert list(inp.grades["models"])[-1] == "meridian_fit"
    inp.grades["models"]["meridian_fit"]["channels"].pop("tv")
    (on_air,) = [r["cells"][1]["t"] for r in appendix.data_checks(business.Facts(inp)).data["rows"]
                 if r["cells"][0]["t"] == "TV"]
    assert on_air == "100%"


def test_the_channel_is_not_ranked_or_graded(deck):
    f, slides, _ = deck["en"]
    assert f.inp.grade("tv") == "B"                  # the grades file does grade it
    assert f.grade["tv"] == "–" and "tv" not in f.channels
    (top,) = [s for s in slides if s.kind == "top10"]
    (tv,) = [x for x in top.data["findings"] if x["head"].startswith("TV, ")]
    assert tv["grade"] == "–"
    (budget_map,) = [s for s in slides if s.kind == "map"]
    assert {p["channel"] for p in budget_map.data["points"]} == {"Paid search", "Paid social", "Online video"}
    # The curves show the other three, and none of them twice.
    (curves,) = [s for s in slides if s.kind == "curves"]
    assert [p["channel"] for p in curves.data["panels"]] == ["Paid search", "Online video", "Paid social"]
    # Its own page says so in its headline, and claims nothing "in every model".
    (tv,) = [s for s in slides if s.kind == "deepdive" and "TV" in s.headline]
    assert tv.headline == "TV isn't graded: Meridian doesn't include it."
    assert not any("in every model" in x for x in texts(tv))
    # A page on the grade for each channel that has one.
    assert len([s for s in slides if s.kicker.endswith("THE GRADE")]) == len(f.channels) == 3


def test_a_slide_that_shows_it_without_a_grade_gives_the_reason(deck):
    slides = deck["en"][1]
    shown = [s for s in slides if business._shows_not_graded(s.data) and s.kind not in ("exec", "top10")]
    assert len(shown) > 3
    for s in shown:
        assert any(re.search(r"TV isn't .*graded: Meridian doesn't include it\.", x) for x in texts(s)), s.kicker
    # The other reason, for a channel the grades don't cover, isn't given.
    assert not any(business.rules.NOT_GRADED_NOTE in s.footnotes for s in slides)


# ------------------------------------------------------------ the words

EXPECTED = {
    "en": {
        "exec": ["TV, your biggest budget (45%), isn't ranked or graded: Meridian doesn't include it.",
                 "Hierarchical Bayesian puts it at 2.64 per $1 and PyMC-Marketing at 2.68.",
                 "; hold TV until every model includes it.", "Fit Meridian again with TV in it."],
        "questions": ["The two models that include every channel put it at 2.41–2.43 per $1",
                      "Of the two models that include every channel, neither sits above it.",
                      "TV isn't in this answer: Meridian doesn't include it."],
        "top10": ["TV, your biggest budget (45%), isn't ranked or graded: Meridian doesn't include it.",
                  "TV isn't graded: Meridian doesn't include it."],
        "returns": ["TV (45% of media spend) isn't ranked here: Meridian doesn't include it. "
                    "Some of TV's effect may be in Meridian's other returns."],
        "map": ["Your largest budget, TV, isn't on this map: Meridian doesn't include it."],
        "diverge": ["TV isn't shown: Meridian doesn't include it."],
        # The next largest budget isn't put in TV's place.
        "curves": ["TV isn't shown: Meridian doesn't include it.",
                   "The next dollar of paid search still returns about $2.70."],
        "scenarios": ["These scenarios use the two models that include every channel. Meridian doesn't include TV.",
                      "not in every model"],
        "breakdown": ["Meridian isn't shown: it doesn't include TV, so TV's effect may be in its base sales."],
        "hbars": ["Of the three channels every model includes, paid search probably drove the most revenue."],
        "deepdive": ["TV isn't graded: Meridian doesn't include it."],
        "table": ["Doesn't include TV",
                  "The flat plan moves money from paid social and online video, which no scenario raises, to TV and "
                  "paid search. Hold TV until every model includes it."],
        "roadmap": ["Fit Meridian again with TV in it"],
    },
    "fr": {
        "exec": ["TV, votre plus gros budget (45 %) : ni rang ni niveau de preuve, car Meridian ne l'inclut pas.",
                 "; maintenir TV jusqu'à ce que tous les modèles l'incluent.", "Réajuster Meridian en y incluant TV."],
        "questions": ["TV n'entre pas dans cette réponse : Meridian ne l'inclut pas."],
        "top10": ["TV : sans niveau de preuve, car Meridian ne l'inclut pas."],
        "returns": ["TV (45 % des dépenses média) n'entre pas dans ce classement : Meridian ne l'inclut pas. "
                    "Une partie de l'effet de TV peut se retrouver dans les autres rendements de Meridian."],
        "map": ["Votre plus gros budget, TV, n'est pas sur cette carte : Meridian ne l'inclut pas."],
        "curves": ["TV n'apparaît pas ici : Meridian ne l'inclut pas."],
        "scenarios": ["Ces scénarios utilisent les deux modèles qui incluent tous les canaux. "
                      "Meridian n'inclut pas TV."],
        "breakdown": ["Meridian n'apparaît pas : il n'inclut pas TV, dont l'effet peut donc se retrouver "
                      "dans sa base."],
        "deepdive": ["TV : sans niveau de preuve, car Meridian ne l'inclut pas."],
        "table": ["N'inclut pas TV"],
        "diverge": ["TV n'apparaît pas ici : Meridian ne l'inclut pas."],
        "roadmap": ["Réajuster Meridian en y incluant TV"],
    }}


@pytest.mark.parametrize("lang, kind", [(lang, kind) for lang, kinds in EXPECTED.items() for kind in kinds])
def test_each_slide_names_the_channel_and_the_model(deck, lang, kind):
    found = said(deck[lang][1], kind)
    for sentence in EXPECTED[lang][kind]:
        assert any(sentence in x for x in found), sentence


def test_the_summary_says_it_in_its_findings_not_in_a_footnote(deck):
    (s,) = [s for s in deck["en"][1] if s.kind == "exec"]
    assert any("isn't ranked or graded" in x["head"] for x in s.data["findings"])
    assert not any("isn't ranked or graded" in x for x in s.footnotes)


def test_the_build_notes_say_what_to_do(deck):
    assert ("tv isn't ranked or graded: meridian_fit doesn't include it. If it has tv under another name, "
            "use one name in every fit config and fit again.") in deck["en"][2]


def test_the_sentences_are_drawn(deck):
    pytest.importorskip("reportlab")
    from rapid_mmm.report.draw import lay_out
    for kind in ("exec", "map", "returns", "breakdown", "curves"):
        (s,) = [s for s in deck["en"][1] if s.kind == kind]
        drawn = " ".join(p["s"] for p in lay_out(s) if p["t"] == "text")
        assert "Meridian" in drawn and re.search(r"doesn't\s+include", drawn), kind


def test_no_test_is_named_while_the_largest_budget_is_missing(deck):
    f = deck["en"][0]
    assert next_test.choose(f).waits_for == "tv"
    assert any("so the models can't say yet which channel matters most to test" in x
               for x in said(deck["en"][1], "questions"))
    (road,) = [s for s in deck["en"][1] if s.kind == "roadmap"]
    assert not any("test" in x for step in road.data["steps"] for x in step["items"])


# ----------------------------------------- another channel, another model

def left_without(run: Path, **gone: str) -> report_data.Inputs:
    """The run with channels out of its loaded results: engine="tv social"."""
    inp = deepcopy(loaded(run))
    for engine, channels in gone.items():
        (m,) = [m for m in inp.models.values() if m.engine == engine]
        for r in (m.results, *m.results.geos.values()):
            for c in channels.split():
                r.channels.pop(c)
        inp.models[m.key] = model_stats(m.key, m.engine, m.results, m.status)
    return inp


def test_a_smaller_missing_channel_leaves_the_recommended_test():
    f = business.Facts(left_without(E_RUN, meridian="crm"))
    assert f.share["crm"] < 0.05 and next_test.waits_for(f, "tv") is None


@pytest.mark.parametrize("named, waits", [("olv", "social"), ("search", "social"), ("tv", None)])
def test_the_test_to_name_must_have_the_bigger_budget(monkeypatch, named, waits):
    """Social isn't the largest budget here. A test on a smaller one, or on
    one of the same size, waits for it."""
    share = {"tv": .5, "social": .2, "olv": .2, "search": .1}
    f = SimpleNamespace(graded=True, missing={"social": ["m"]}, share=share, only_second_model=lambda: False)
    monkeypatch.setattr(next_test, "order", lambda f: ["tv", "olv", "search"])
    monkeypatch.setattr(next_test, "_choose", lambda f, channels: next_test.Choice(top=named, channel=named))
    got = next_test.choose(f)
    assert got.waits_for == waits and got.channel == (None if waits else named)


def test_a_second_kind_of_model_comes_before_the_missing_channel():
    """No test raises a grade until there is one, whatever the budgets."""
    f = SimpleNamespace(graded=True, missing={"social": ["m"]}, share={"tv": .5, "social": .5},
                        only_second_model=lambda: True)
    assert next_test.waits_for(f, None) is None


def test_without_a_whole_model_by_region_there_are_no_regional_pages():
    """hb is the only model of business E with regions."""
    f = business.Facts(left_without(E_RUN, hb="crm"))
    assert not [m for m in f.whole if m.regions]
    slides, notes = business.build(f.inp)
    assert not [s for s in slides if s.kind == "region"]
    assert "region_slides: left out (no model with regions includes every channel)." in notes
    assert any("No regional pages: no model with regions includes every channel." in x
               for s in slides for x in texts(s))


def test_the_finding_about_regions_needs_a_model_with_every_channel(deck):
    """hb is the only model of business F with regions."""
    about = "Media's share of revenue is"
    assert any(about in x for x in said(deck["en"][1], "top10"))
    f = business.Facts(left_without(F_RUN, hb="tv"))
    assert not any(about in x for x in texts(business.top10(f)))


def test_regional_pages_show_the_channel_and_dont_rank_it():
    """CRM returns most in every region of business E."""
    whole, f = (business.Facts(i) for i in (loaded(E_RUN), left_without(E_RUN, meridian="crm")))
    before, after = ([s for s in appendix.region_slides(x) if s.kind == "region"] for x in (whole, f))
    assert len(after) == len(before) > 1 and all("CRM" in s.headline for s in before)
    for s in after:
        assert "CRM" in [r["label"] for r in s.data["bars"]["rows"]]
        assert "CRM" not in s.headline and "CRM" not in json.dumps(s.data["strip"], default=str)
        assert s.footnotes[0] == "CRM isn't ranked or graded: Meridian doesn't include it."
    was, now = appendix.region_returns(whole), appendix.region_returns(f)
    assert now.data["rows"] == was.data["rows"] and now.data["cells"] == was.data["cells"]
    assert "CRM" in was.headline and "CRM" not in now.headline
    assert now.footnotes[0] == "CRM isn't ranked or graded: Meridian doesn't include it."


def test_the_impressions_slide_calls_it_not_graded():
    """"Unclear" is the word for a C, and the channel has no grade."""
    f = business.Facts(left_without(E_RUN, meridian="tv"))
    said = {"en": "TV isn't graded", "fr": "TV n'a pas de niveau de preuve"}
    for lang, words in said.items():
        with i18n.use(lang, f.inp.currency):
            head = spaced(appendix.effectiveness(f).headline)
        assert head.endswith(f"{words}."), head


def test_with_one_channel_in_every_model_the_regional_pages_rank_nothing():
    f = business.Facts(left_without(F_RUN, pymc="tv social", meridian="olv"))
    assert f.channels == ["search"]
    for s in appendix.region_slides(f):
        if s.kind == "region":
            assert "leads" not in s.headline and "trails" not in s.headline
            assert [k for k, _ in s.data["strip"]] == ["VERSUS NATIONAL", "IMPLICATION"]


# ------------------------------------------- several channels, one whole model

@pytest.fixture(scope="module", params=["en", "fr"])
def only_hb_built(request):
    """Business F: TV out of Meridian, paid social out of PyMC-Marketing."""
    inp = left_without(F_RUN, meridian="tv", pymc="social")
    with i18n.use(request.param, inp.currency):
        slides, _ = business.build(inp)
        return request.param, business.Facts(inp), slides


@pytest.fixture
def only_hb_is_whole(only_hb_built):
    """The same, in its language for one test only: a language left on by the
    shared fixture reached every test after it."""
    lang, f, slides = only_hb_built
    with i18n.use(lang, f.inp.currency):
        yield lang, f, slides


def test_the_summary_and_the_top_10_have_room_for_every_missing_channel(only_hb_is_whole):
    pytest.importorskip("reportlab")
    from rapid_mmm.report.draw import FOOTER_LINE, lay_out
    lang, f, slides = only_hb_is_whole
    assert set(f.channels) == {"olv", "search"}
    by_kind = {s.kind: s for s in slides}
    footer = {p["s"] for p in lay_out(by_kind["agenda"]) if p["t"] == "text" and p["y"] > FOOTER_LINE}
    for kind in ("exec", "top10", "returns", "map", "curves", "scenarios", "breakdown", "questions"):
        s = by_kind[kind]
        low = {p["s"] for p in lay_out(s) if p["t"] == "text" and p["s"] and p["y"] > FOOTER_LINE}
        assert low <= footer | {p for p in low if p.isdigit()}, (kind, low - footer)
    heads = [spaced(x["head"]) for x in by_kind["exec"].data["findings"]]
    if lang == "en":
        assert "TV, your biggest budget (45%), isn't ranked or graded: Meridian doesn't include it." in heads
        assert any(re.fullmatch(r"Paid social \(\d+% of media spend\) isn't ranked or graded: "
                                r"PyMC-Marketing doesn't include it\.", h) for h in heads)


def test_with_one_whole_model_nothing_reads_as_several(only_hb_is_whole):
    lang, f, slides = only_hb_is_whole
    assert [m.engine for m in f.whole] == ["hb"]
    if lang == "en":
        words = {spaced(x) for s in slides for x in [s.headline, *texts(s)]}
        assert any("the one model that includes every channel" in w for w in words)
        assert not any("the one models" in w or "the 1 model" in w or "both models that include" in w for w in words)
        # The map's headline names TV, the largest budget, and the slide the other.
        assert "Paid social isn't shown: PyMC-Marketing doesn't include it." in said(slides, "map")


@pytest.mark.parametrize("n, ranges, below", [
    (1, "The one model that includes every channel doesn't give a 90% range",
     "The one model that includes every channel sits below it."),
    (2, "Neither of the two models that include every channel gives a 90% range",
     "Of the two models that include every channel, neither sits above it."),
    (3, "None of the three models that include every channel gives a 90% range",
     "Of the three models that include every channel, none sits above it, three below.")])
def test_none_of_two_models_is_neither(n, ranges, below):
    assert i18n.t("q.drives_no_range_whole", n=n) == f"{ranges}, so this can't be confirmed yet."
    assert i18n.t("q.profit_partly_whole", be="2.50", n=n, above=0, below=n) == f"Breakeven is 2.50. {below}"


def test_the_next_dollar_beside_the_scenarios_is_the_whole_models(only_hb_is_whole):
    """The slide says its scenarios use one model, so its last column does too."""
    lang, f, slides = only_hb_is_whole
    (plan,) = [s for s in slides if s.headline_rule == "a7.where_money_moves"]
    (hb,) = f.whole
    with i18n.use(lang, f.inp.currency):
        want = [fmt.ratio(hb.channels[c].mroi) for c in f.every]
    assert [r["cells"][-1]["t"] for r in plan.data["rows"][:-1]] == want


def test_the_cover_counts_the_channels_with_a_grade():
    inp = left_without(F_RUN, meridian="tv")
    assert "for three of four channels" in business.cover(business.Facts(inp)).data["subtitle"]
    inp.grades = deepcopy(inp.grades)
    inp.grades["headline"].pop("search")
    f = business.Facts(inp)
    assert f.grade["search"] == "–"
    assert "for two of four channels" in business.cover(f).data["subtitle"]


def test_a_run_without_grades_says_only_which_model_lacks_the_channel():
    """No channel has a grade there, so the missing model isn't the reason."""
    inp = left_without(F_RUN, meridian="tv")
    inp.grades = None
    slides, _ = business.build(inp)
    words = {spaced(x) for s in slides for x in [s.headline, *texts(s), *s.footnotes]}
    assert not any("graded: Meridian" in w for w in words - said(slides, "exec", "top10"))
    assert any(w == "Meridian doesn't include TV." for w in words)
    assert "The channels aren't graded yet, so no test is ranked." in words
    assert "one evidence grade per channel" not in spaced(business.cover(business.Facts(inp)).data["subtitle"])


def test_a_national_run_names_the_channel_too(tmp_path):
    from test_one_series_wording import REGION, make
    folder = make(tmp_path / "national", "national")
    inp = load(folder / "report.json")
    (m,) = [m for m in inp.models.values() if m.engine == "pymc"]
    m.results.channels.pop("tv")
    inp.models[m.key] = model_stats(m.key, m.engine, m.results, m.status)
    slides, _ = business.build(inp)
    words = [spaced(x) for s in slides for x in [s.headline, *texts(s), *s.footnotes]]
    about = [w for w in words if "PyMC-Marketing doesn't include" in w]
    assert about and not any(REGION.search(w) for w in about)
    assert not any("No regional pages" in w for w in words)


# --------------------------------------------------- when nothing adds up

def test_two_names_for_one_channel_stop_the_report(tmp_path):
    """Business F's paid social is "social" in one model, "facebook" and
    "instagram" in the others. The three names hold the same spend twice."""
    d = copied(tmp_path)
    for name in ("pymc_fit", "meridian_fit"):
        split(d / name, "social", ["facebook", "instagram"])
    with pytest.raises(UserValueError) as e:
        load(d / F_RUN.name)
    said = str(e.value)
    assert ("no model in this run includes every channel: hb_fit doesn't have facebook, instagram; "
            "pymc_fit doesn't have social; meridian_fit doesn't have social.") in said
    assert ("the report's totals (revenue from media, profit, the budget scenarios) need a model "
            "fitted on every channel.") in said
    assert ("if two of these names are the same channel, give it one name in every fit config and fit again. "
            "Otherwise fit one model with every channel.") in said


def test_each_model_missing_a_different_channel_stops_the_report():
    def pair(**gone):
        return {k: m for k, m in left_without(F_RUN, **gone).models.items() if m.engine != "pymc"}
    report_data.check_channels(pair(meridian="tv"))              # hb has both
    with pytest.raises(UserValueError, match="no model in this run includes every channel"):
        report_data.check_channels(pair(meridian="tv", hb="social"))


def test_no_channel_in_every_model_stops_the_report():
    """hb has every channel, and the other two share none."""
    models = left_without(F_RUN, meridian="tv social", pymc="olv search").models
    with pytest.raises(UserValueError) as e:
        report_data.check_channels(models)
    assert ("no channel is in every model of this run: hb_fit has olv, search, social, tv; "
            "pymc_fit has social, tv; meridian_fit has olv, search.") in str(e.value)
    assert e.value.next_step == "use the same channel names in every fit config, and fit again."


@pytest.mark.parametrize("r_hat, why", [(2.0, "it failed its health check"), (None, "its health can't be judged")])
def test_a_channel_only_a_left_out_model_has_stops_the_report(tmp_path, r_hat, why):
    """The report leaves a failed model's figures out. Its channel was paid
    for all the same, and no other model says what it returned."""
    d = copied(tmp_path)
    path = d / "meridian_fit" / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["health"] = {**info["health"], "max_r_hat": r_hat} if r_hat else {}
    path.write_text(json.dumps(info), encoding="utf-8")
    # Left out, and the others have every channel.
    assert load(d / F_RUN.name).left_out == {"meridian_fit": "FAIL" if r_hat else "UNKNOWN"}
    for name in ("hb_fit", "pymc_fit"):
        take_out(d / name, "tv")
    with pytest.raises(UserValueError) as e:
        load(d / F_RUN.name)
    assert ("no model in this run includes every channel: hb_fit doesn't have tv; pymc_fit doesn't have tv. "
            f"meridian_fit has tv, but the report leaves it out because {why}.") in str(e.value)
    assert e.value.next_step == "fix that model and fit it again, or add tv to a model that passes."


def test_the_advice_covers_both_reasons_when_both_apply():
    """A left-out model's own channel, and names the others don't share."""
    models = left_without(F_RUN, hb="social", pymc="olv", meridian="olv").models
    with pytest.raises(UserValueError) as e:
        report_data.check_channels(models, {"robyn_fit": ["tv", "radio"], "old_fit": ["print"]},
                                   {"robyn_fit": "FAIL", "old_fit": "FAIL"})
    assert e.value.next_step == (
        "if two of these names are the same channel, give it one name in every fit config and fit again. "
        "Otherwise fit one model with every channel. Fix those models and fit them again, or add print, radio "
        "to a model that passes.")


# --------------------------------------------- a spend column that isn't there

def _b_run(tmp_path: Path, change) -> Path:
    """A run file for business B, whose hb config names a column per creative."""
    config = json.loads((B / "hb_config.json").read_text(encoding="utf-8"))
    change(config)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shutil.copytree(B / "hb_sample", tmp_path / "hb_sample")
    shutil.copy(B / "weekly.csv", tmp_path / "weekly.csv")
    run = tmp_path / "report.json"
    run.write_text(json.dumps({"client": "Business B", "date_column": "week",
                               "models": {"hb": {"export": "hb_sample", "engine": "hb"}},
                               "weekly_data": "weekly.csv", "config": "config.json"}), encoding="utf-8")
    return run


def test_a_channel_without_a_spend_column_stops_the_report(tmp_path):
    def no_tv(config):
        columns = config["creatives"]["spend_columns"]
        config["creatives"]["spend_columns"] = {k: v for k, v in columns.items() if v[0] != "tv"}
    with pytest.raises(UserValueError, match="names no spend column for tv"):
        load(_b_run(tmp_path, no_tv))


def test_a_creative_missing_from_the_weekly_data_stops_the_report(tmp_path):
    def renamed(config):
        columns = config["creatives"]["spend_columns"]
        columns["tv_brand_60s_spend"] = columns.pop("tv_brand_30s_spend")
    with pytest.raises(UserValueError) as e:
        load(_b_run(tmp_path, renamed))
    assert "the weekly data doesn't have these spend columns: tv ('tv_brand_60s_spend')." in str(e.value)


# -------------------------------------------------- comparing the models

@pytest.fixture(scope="module")
def fits(no_tv):
    return {k: m.results for k, m in load(no_tv).models.items()}


def test_the_comparison_names_the_model_that_lacks_a_channel(fits):
    warned = compare.compare_models(fits)["warnings"]
    assert "tv isn't compared: meridian_fit doesn't include it." in warned
    assert "meridian_fit's budget advice isn't compared: it doesn't include tv." in warned
    assert not any("only one model" in w for w in warned)


def test_channels_missing_together_share_a_sentence(fits):
    two = dict(fits)
    two["pymc_fit"] = deepcopy(fits["pymc_fit"])
    two["pymc_fit"].channels.pop("tv")
    two["meridian_fit"] = deepcopy(fits["meridian_fit"])
    two["meridian_fit"].channels.pop("social")
    assert compare.lacking_notes(two) == [
        "social isn't compared: meridian_fit doesn't include it.",
        "tv isn't compared: pymc_fit and meridian_fit don't include it.",
        "pymc_fit's budget advice isn't compared: it doesn't include tv.",
        "meridian_fit's budget advice isn't compared: it doesn't include social and tv."]
    two["pymc_fit"].channels.pop("social")
    assert compare.lacking_notes(two)[0] == ("social and tv aren't compared: pymc_fit and meridian_fit "
                                             "don't include them.")


def test_budget_advice_is_compared_between_models_with_every_channel(fits):
    advice = compare.compare_models(fits)["optimizer"]
    assert set(advice["expected_gain"]) == {"hb_fit", "pymc_fit"}
    assert advice["channels"] and all(set(r["directions"]) == {"hb_fit", "pymc_fit"} for r in advice["channels"])
    # Two models are "both", though the comparison has three.
    assert not any(r["verdict"].startswith("all ") for r in advice["channels"])


def test_one_whole_model_leaves_no_advice_to_compare(fits):
    out = compare.compare_models({k: fits[k] for k in ("hb_fit", "meridian_fit")})
    assert out["optimizer"]["channels"] == [] and out["optimizer"]["expected_gain"] == {}
    assert out["optimizer"]["note"] == compare.NO_ADVICE
    assert "budget advice" not in out["summary"]


def test_the_limit_is_stated_with_or_without_advice_to_compare(fits):
    """docs/schemas/compare_models.json always has the limit as an object."""
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((DATA.parent / "docs" / "schemas" / "compare_models.json").read_text(encoding="utf-8"))
    limits = []
    for names in (("hb_fit", "pymc_fit", "meridian_fit"), ("hb_fit", "meridian_fit")):
        out = json.loads(json.dumps(compare.compare_models({k: fits[k] for k in names})))
        limits.append(out["optimizer"]["max_change"])
        assert [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(out)
                if "optimizer" in e.absolute_path] == []
    assert limits[0] == limits[1] and limits[0]["share"] == 0.3


def test_the_limits_by_grade_name_the_channel_without_advice_to_compare(fits):
    limits = grade_limits.read(DATA / "business_f")
    out = compare.compare_models({k: fits[k] for k in ("hb_fit", "meridian_fit")}, channel_limits=limits)
    assert out["optimizer"]["channels"] == []
    assert set(out["optimizer"]["max_change"]["by_channel"]) == {"tv", "search", "social", "olv"}


# ----------------------------------------------------------- the dashboard

@pytest.fixture(scope="module")
def page(no_tv, tmp_path_factory):
    return dashboard.build(None, tmp_path_factory.mktemp("page"), run=no_tv, langs=["en", "fr"])


SHOWN = {
    "en": {"overview": ["Meridian doesn't include TV (C$20.37M of spend), so its totals can't be set beside "
                        "the other models'."],
           "compare": ["TV isn't compared: Meridian doesn't include it.",
                       "Meridian's budget advice isn't compared: it doesn't include TV."],
           "channels": ["TV: not in this model", "TV isn't graded: Meridian doesn't include it."]},
    "fr": {"overview": ["Meridian n'inclut pas TV (20,37 M $CA de dépenses) : ses totaux ne se comparent donc pas "
                        "à ceux des autres modèles."],
           "compare": ["TV n'entre pas dans la comparaison : Meridian ne l'inclut pas.",
                       "Les conseils budgétaires de Meridian ne sont pas comparés : il n'inclut pas TV."],
           "channels": ["TV : pas dans ce modèle", "TV : sans niveau de preuve, car Meridian ne l'inclut pas."]}}


@pytest.mark.parametrize("lang", list(SHOWN))
def test_the_page_says_it_in_each_language(node, page, lang):  # noqa: F811
    got = read_page(node, page, f"?lang={lang}")
    assert not got.get("errors"), got.get("errors")
    for tab, sentences in SHOWN[lang].items():
        visible = spaced(" ".join(got["tabs"][tab]["visible"]))
        for sentence in sentences:
            assert sentence in visible, (tab, sentence)


def test_the_page_shows_no_grade_for_it(no_tv):
    """The grades file does grade it, on the runs where every model has it."""
    run = dashboard.load_run(no_tv)
    shown = dashboard.build_payload(run.models, run.labels, run)["grades"]["channels"]
    assert {c: g["roi"] for c, g in shown.items()} == {"tv": None, "search": "C", "social": "B", "olv": "B"}


def test_the_contributions_chart_has_no_figure_for_it(node, page):  # noqa: F811
    got = read_page(node, page, "?lang=en")
    (chart,) = [c for tab in got["tabs"].values() for c in tab["charts"] if "Share of total outcome by source" in c["title"]]
    (tv,) = [d for d in chart["datasets"] if d["label"] == "TV"]
    at = chart["labels"].index("Meridian")
    assert tv["data"][at] is None and all(v for i, v in enumerate(tv["data"]) if i != at)
    assert not any(t.startswith("TV: 0") for t in chart["tooltips"])


def test_a_run_with_every_channel_in_each_model_says_none_of_it():
    run = dashboard.load_run(F_RUN)
    payload = dashboard.build_payload(run.models, run.labels, run)
    assert "lacks" not in payload and "left_out" not in payload["grades"]
    assert not any("include" in w for w in payload["compare_warnings"])
    assert "from the models that include" not in json.dumps(payload["limit_notes"], default=str)


def test_with_one_other_model_the_page_says_the_other_models_totals(fits):
    """And without a spend figure where no model shown has the channel, as in
    a region only that model covers."""
    two = {k: fits[k] for k in ("hb_fit", "meridian_fit")}
    labels = {"models": {"hb_fit": "Hierarchical Bayesian", "meridian_fit": "Meridian"}, "channels": {"tv": "TV"}}
    assert dashboard.lacks_text(two, two, labels) == {
        "meridian_fit": "Meridian doesn't include TV (C$20.37M of spend), so its totals can't be set beside "
                        "the other model's."}
    alone = {"meridian_fit": two["meridian_fit"]}
    assert dashboard.lacks_text(alone, two, labels) == {"meridian_fit": "Meridian doesn't include TV."}


def test_the_page_compares_its_totals_only_with_models_that_have_the_channel(fits):
    """With TV missing from two of three, Meridian's totals can stand beside
    PyMC-Marketing's."""
    two = {**fits, "pymc_fit": deepcopy(fits["pymc_fit"])}
    two["pymc_fit"].channels.pop("tv")
    labels = {"models": {"meridian_fit": "Meridian", "pymc_fit": "PyMC-Marketing"}, "channels": {"tv": "TV"}}
    assert dashboard.lacks_text(two, two, labels) == {
        k: f"{v} doesn't include TV (C$20.37M of spend), so its totals can't be set beside those of a model "
           "that does." for k, v in (("pymc_fit", "PyMC-Marketing"), ("meridian_fit", "Meridian"))}


@pytest.mark.parametrize("lang, sentence", [
    ("en", "The limit for TV uses its grade from the models that include it."),
    ("fr", "La limite de TV suit son niveau de preuve chez les modèles qui l'incluent.")])
def test_the_optimiser_says_whose_grade_limits_the_channel(no_tv, lang, sentence):
    """The page calls TV not graded, and the tools limit it by the grade on file."""
    run = dashboard.load_run(no_tv)
    with i18n.use(lang, "CAD"):
        notes = dashboard.build_payload(run.models, run.labels, run)["limit_notes"]
        assert all(spaced(n).endswith(sentence) for n in notes["hb_fit"][dashboard.GRADE_LIMIT].values())
        assert not any(sentence in spaced(n) for m, by in notes.items() for lim, of in by.items()
                       for n in of.values() if m == "meridian_fit" or lim != dashboard.GRADE_LIMIT)


# -------------------------------------------------------------- grading

def test_grading_goes_on_when_the_uncalibrated_fit_lacks_the_tested_channel(tmp_path):
    """Business E's calibrated Meridian fit is compared with the uncalibrated
    one on TV, the channel its test was on."""
    e = DATA / "business_e"
    man = json.loads((e / "grading.json").read_text(encoding="utf-8"))
    spec = man["models"]["meridian_calibrated"]
    pair = Path(shutil.copytree(e / man["models"][spec["uncalibrated"]]["export"], tmp_path / "meridian_fit"))
    take_out(pair, "tv")
    out = grading.grade_dataset(e / man["diagnosis_config"], {"meridian_calibrated": {
        "export": e / spec["export"], "config": e / spec["config"], "uncalibrated": pair}})
    tv = out["models"]["meridian_calibrated"]["channels"]["tv"]
    assert (f"{grades.PRIOR_CHECK_NOT_ASSESSED}: the uncalibrated fit doesn't include this channel, so whether "
            "the prior moved the estimate wasn't checked") in tv["set_by"] + tv["also_limited_by"]
    assert tv["roi_grade"] in ("C", "D")
    # Its answer, its step and the client's reason say the pair lacks the
    # channel, not that there is no pair.
    test = tv["questions"]["test"]
    assert test["letter"] == "C" and "the uncalibrated fit doesn't include this channel" in test["reason"]
    # The test's own record has a step too, so there are two.
    assert test["fix"] == "Check the test's design, then rerun it. Fit the uncalibrated model again with this channel."
    (reason,) = [r for r in tv["set_by"] + tv["also_limited_by"] if grades.PAIR_LACKS_CHANNEL in r]
    assert "the version fitted without it doesn't include this channel" in grades.client_words(reason)
