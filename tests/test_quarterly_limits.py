"""0.12.4: the scenario slides show how far each grade lets spend move in one
quarter, beside every move that goes further (part of issue 143).

Before, only a D was flagged, so "+30%" on a channel graded C read as a move
to make at once, two pages after the report said to hold it.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("scipy")
pytest.importorskip("reportlab")

from rapid_mmm import grades, i18n  # noqa: E402
from rapid_mmm.report import answers, appendix, business, draw_appendix  # noqa: E402
from rapid_mmm.report.data import load  # noqa: E402
from rapid_mmm.report.draw import lay_out  # noqa: E402
from rapid_mmm.report.layout import Canvas, text_width  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"c": ("data/business_c/report_2026-12-14.json", "data/business_c/grades.json"),
        "d": ("data/business_d/report.json", "data/business_d/grades.json"),
        "e": ("data/business_e/report.json", "data/business_e/grades.json"),
        "f": ("data/business_f/report_2026-12-23.json", "data/business_f/grades.json")}
UNGRADED = "data/business_c/report_2026-12-13.json"
QUARTER = {"A": 30, "B": 15, "C": 5}           # decided 2026-12-21
PACE = {"en": "{g}: at most {n}% a quarter", "fr": "{g}\u00a0: {n}\u202f% max. par trimestre"}
NOTE = {"en": "A quarterly limit marks a move too large for one quarter. Yearly figures apply once every move "
              "is complete, which can take several years.",
        "fr": "Une limite trimestrielle signale un mouvement trop grand pour un trimestre. Les montants annuels "
              "s'appliquent une fois tous les mouvements terminés, ce qui peut prendre plusieurs années."}
PAD = 24                                       # inside a card, left and right
MOVES_D = {"en": "Moves graded D are flagged", "fr": "Les mouvements de niveau D sont signalés"}


class Built:
    """One run's scenario slides in one language."""

    def __init__(self, f):
        self.f = f
        self.overview = appendix.scenarios_overview(f)
        self.regions = [s for s in appendix.region_slides(f) if s.kind == "scenarios"]
        self.slides = [self.overview, *self.regions]
        self.drawn = [lay_out(s) for s in self.slides]


@pytest.fixture(scope="module")
def built():
    inputs, made = {}, {}

    def get(b, lang="en"):
        if b not in inputs:
            inputs[b] = load(ROOT / (UNGRADED if b == "ungraded" else RUNS[b][0]))
        if (b, lang) not in made:
            with i18n.use(lang, inputs[b].currency):
                f = business.Facts(inputs[b])
                if (b, "en") in made:          # the plans hold numbers, no words
                    f._scen = made[b, "en"].f._scen
                made[b, lang] = Built(f)
        return made[b, lang]
    return get


def _grades(b):
    head = json.loads((ROOT / RUNS[b][1]).read_text(encoding="utf-8"))["headline"]
    return {c: h["roi_grade"] for c, h in head.items()}


def _shown(change: str) -> int:
    """The percentage a reader sees: "−50%" is 50."""
    return int(re.sub(r"\D", "", change))


def _moves(slide):
    return [(c, mv) for card in slide.data["cards"] for mv, c in zip(card["moves"], card["move_keys"])]


# ---------------------------------------------------------- which moves

@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b", list(RUNS))
def test_every_move_past_its_grades_quarter_shows_the_limit(built, b, lang):
    """Counted from the page's own percentages and the grades file, on the
    national slide and every regional one."""
    g, seen = _grades(b), {"past": 0, "within": 0, "D": 0}
    for s in built(b, lang).slides:
        for c, (_, change, _, _, pace) in _moves(s):
            past = g[c] in QUARTER and _shown(change) > QUARTER[g[c]]
            assert pace == (PACE[lang].format(g=g[c], n=QUARTER[g[c]]) if past else None), (s.kicker, c, change)
            seen["D" if g[c] == "D" else "past" if past else "within"] += 1
    assert seen["D" if b == "c" else "past"], seen


def test_the_samples_show_a_b_and_a_c_limit_and_moves_within_them(built):
    paces = {mv[4] for b in RUNS for s in built(b).slides for _, mv in _moves(s)}
    assert {"B: at most 15% a quarter", "C: at most 5% a quarter", None} <= paces
    within = [(c, mv[1]) for c, mv in _moves(built("f").overview) if mv[4] is None]
    assert ("tv", "−5%") in within and ("tv", "+10%") in within       # a B, inside its 15%


def _f_with(built, grade, limit=None):
    """Business F's facts, with TV at ``grade`` and, if given, the run's own
    limit for it."""
    f = copy.copy(built("f").f)
    f.grade = {**f.grade, "tv": grade}
    f.inp = copy.copy(f.inp)
    f.inp.grades = copy.deepcopy(f.inp.grades)
    h = f.inp.grades["headline"]["tv"]
    h["roi_grade"] = grade
    h.pop("buying", None)
    if limit is not None:
        h["buying"] = {"limit_pct": limit}
    return f


@pytest.mark.parametrize("grade,change,said", [
    ("A", .30, None), ("A", -.31, "A: at most 30% a quarter"),
    ("B", .15, None), ("B", .154, None),               # shown as +15%, which is the limit
    ("B", .156, "B: at most 15% a quarter"), ("B", -.156, "B: at most 15% a quarter"),
    ("C", -.05, None), ("C", .06, "C: at most 5% a quarter"),
    ("D", .50, None), ("–", .50, None)])
def test_the_limit_is_judged_on_the_move_as_shown(built, grade, change, said):
    assert appendix._pace(_f_with(built, grade), "tv", change) == said


def test_the_default_limits_are_the_grades_own():
    assert {g: v for g, v in grades.DEFAULT_BUYING_LIMITS.items() if g != "D"} == QUARTER


def test_a_runs_own_limits_are_used(built):
    """buying_limits.json beside the models sets them; the channel's grade
    page gives the same figure."""
    f = _f_with(built, "B", 12.5)
    assert appendix._pace(f, "tv", .13) == "B: at most 12.5% a quarter"
    assert appendix._pace(f, "tv", .12) is None
    h = f.inp.headline("tv")
    assert "12.5%" in answers.buying_line("B", answers.quarter_limit(h, "B"))
    with i18n.use("fr", f.inp.currency):
        assert appendix._pace(f, "tv", .13) == "B\u00a0: 12,5\u202f% max. par trimestre"


def test_a_move_keeps_its_other_flag_beside_the_limit(built):
    both = [(c, mv[3], mv[4]) for c, mv in _moves(built("d").overview) if mv[3] and mv[4]]
    assert ("olv", "beyond observed spend", "C: at most 5% a quarter") in both
    assert {flag for _, flag, _ in both} == {"beyond observed spend"}


# ------------------------------------------------------------- the note

@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b", list(RUNS))
def test_the_note_explains_only_what_the_slide_shows(built, b, lang):
    x = built(b, lang)
    for s in x.slides:
        paced = any(mv[4] for _, mv in _moves(s))
        assert (NOTE[lang] in s.footnotes[0]) == paced, (s.kicker, s.footnotes[0])
    d_shown = "D" in {_grades(b)[c] for c, _ in _moves(x.overview)}
    assert (MOVES_D[lang] in x.overview.footnotes[0]) == d_shown
    assert "  " not in x.overview.footnotes[0]


def test_the_samples_cover_a_slide_with_and_without_each_sentence(built):
    said = {b: built(b).overview.footnotes[0] for b in RUNS}
    assert {b for b in RUNS if NOTE["en"] in said[b]} == {"d", "e", "f"}
    assert {b for b in RUNS if MOVES_D["en"] in said[b]} == {"c", "d", "e"}


def test_the_note_says_the_figures_when_the_export_gives_no_period(built, monkeypatch):
    monkeypatch.setattr(appendix, "_yearly", lambda f: False)
    f, cards = built("f").f, built("f").overview.data["cards"]
    assert "The figures apply once every move is complete" in appendix._pace_note(f, cards)
    with i18n.use("fr", f.inp.currency):
        assert "Les montants s'appliquent une fois tous les mouvements terminés" in appendix._pace_note(f, cards)


# ----------------------------------------------------------- the drawing

def _boxes(prims):
    """(text, fill, ink, x, y, w, h) of every flag drawn."""
    out = []
    for a, b in zip(prims, prims[1:]):
        if a["t"] == "rect" and a["h"] == 17 and b["t"] == "text":
            out.append((b["s"], a["fill"], b["fill"], a["x"], a["y"], a["w"], a["h"]))
    return out


def _luminance(colour):
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4 for v in parts]
    return .2126 * lin[0] + .7152 * lin[1] + .0722 * lin[2]


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b", list(RUNS))
def test_every_flag_is_drawn_once_amber_for_the_pace_and_red_for_the_rest(built, b, lang):
    x = built(b, lang)
    for s, prims in zip(x.slides, x.drawn):
        want = sorted([(mv[4], "#FDE68A", "#92400E") for _, mv in _moves(s) if mv[4]]
                      + [(mv[3], "#FEE2E2", "#B91C1C") for _, mv in _moves(s) if mv[3]])
        assert sorted(bx[:3] for bx in _boxes(prims)) == want, s.kicker


def test_the_amber_text_is_readable():
    (fill, ink), _ = draw_appendix.PACE, draw_appendix.HOLD
    hi, lo = sorted((_luminance(fill), _luminance(ink)), reverse=True)
    assert (hi + .05) / (lo + .05) >= 4.5          # WCAG AA for small text


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b", list(RUNS))
def test_flags_stay_in_their_card_and_touch_nothing(built, b, lang):
    x = built(b, lang)
    for s, prims in zip(x.slides, x.drawn):
        cards = [p for p in prims if p["t"] == "rect" and p["h"] > 200 and p["w"] < 600]    # not the page
        assert len(cards) == 3
        boxes = _boxes(prims)
        texts = [(p["s"], p["x"], p["y"] - p["size"] * .75, text_width(p["s"], p["w"], p["size"]), p["size"] * .75)
                 for p in prims if p["t"] == "text" and p["anchor"] == "start" and p["s"] not in {bx[0] for bx in boxes}]
        for i, (said, _, _, bx, by, bw, bh) in enumerate(boxes):
            assert any(k["x"] <= bx and bx + bw <= k["x"] + k["w"] and by + bh <= k["y"] + k["h"] for k in cards), \
                (s.kicker, said)
            for other, ox, oy, ow, oh in [(q[0], *q[3:]) for q in boxes[i + 1:]] + texts:
                assert bx + bw <= ox or ox + ow <= bx or by + bh <= oy or oy + oh <= by, (s.kicker, said, other)


def test_the_limit_comes_first_when_a_move_has_two_flags(built):
    x = built("d")
    boxes = {}
    for said, *_, bx, by, _, _ in _boxes(x.drawn[0]):
        boxes.setdefault(round(bx), []).append((by, said))
    pairs = [(a[1], b[1]) for col in boxes.values() for a, b in zip(sorted(col), sorted(col)[1:])
             if b[0] - a[0] == draw_appendix.FLAG_ROW]
    assert pairs and set(pairs) == {("C: at most 5% a quarter", "beyond observed spend")}


# ---------------------------------------------------- room for the regions

@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b,rows,others", [("c", 4, None), ("d", 3, 15), ("e", 4, None), ("f", 4, 8)])
def test_as_many_regions_as_fit_above_the_note(built, b, rows, others, lang):
    """Business D's cards carry two flags on some moves, so its slide has room
    for three regions; the others keep four. The English slides keep the
    reference's 15 px, and no slide goes below 13."""
    x = built(b, lang)
    s = x.overview
    shown = [r["geo"] for r in s.data["table"]["rows"]]
    assert len(shown) == rows
    said = {"en": f"The other {others if others and others > 10 else 'eight'} regions are in the appendix",
            "fr": f"Les {others if others and others > 10 else 'huit'} autres régions sont en annexe"}[lang]
    assert any(said in n for n in s.footnotes) == bool(others), s.footnotes
    assert draw_appendix.scenario_table_fits(s)
    budgets = {r["cells"][1]["t"] for r in s.data["table"]["rows"]}
    sizes = {p["size"] for p in x.drawn[0] if p["t"] == "text" and p["s"] in budgets and p["w"] == "r"}
    assert sizes == {15} if lang == "en" else min(sizes) >= 13, sizes


def test_the_table_no_longer_runs_into_the_note(built):
    """An earlier run of business C has no grades, so every move carries a
    flag. In French its fourth region ended 11 px inside the note."""
    x = built("ungraded", "fr")
    assert len(x.overview.data["table"]["rows"]) == 3
    note = min(p["y"] - p["size"] for p in x.drawn[0]
               if p["t"] == "text" and len(p["s"]) > 20 and x.overview.footnotes[0].startswith(p["s"][:20]))
    assert max(p["y1"] for p in x.drawn[0] if p["t"] == "line" and p["y1"] < 846) < note
    assert not any(mv[4] for _, mv in _moves(x.overview))


def test_the_regions_dropped_are_the_smallest(built, monkeypatch):
    three = [r["geo"] for r in built("d").overview.data["table"]["rows"]]
    monkeypatch.setattr(appendix, "scenario_table_fits", lambda s: True)
    four = [r["geo"] for r in appendix.scenarios_overview(built("d").f).data["table"]["rows"]]
    rev = built("d").f.inp.models[appendix._hb(built("d").f).key].results
    assert len(four) == 4 and set(three) < set(four)
    (gone,) = set(four) - set(three)
    assert rev.for_geo(gone).total_outcome == min(rev.for_geo(g).total_outcome for g in four)


def test_a_table_that_never_fits_keeps_one_region(built, monkeypatch):
    monkeypatch.setattr(appendix, "scenario_table_fits", lambda s: False)
    assert len(appendix.scenarios_overview(built("e").f).data["table"]["rows"]) == 1


# ------------------------------------------------- the models' own figures

def test_french_model_names_take_two_lines_and_english_stays_equal(built):
    for b in ("d", "e"):
        card = next(p for p in built(b, "fr").drawn[0] if p["t"] == "rect" and p["h"] > 200 and p["w"] < 600)
        inner = card["w"] - 2 * PAD
        en, fr = (built(b, k).overview.data["cards"][0]["engines"] for k in ("en", "fr"))
        assert draw_appendix._engine_widths(en, inner) == [inner / len(en)] * len(en)
        widths = draw_appendix._engine_widths(fr, inner)
        assert widths[0] > inner / len(fr) and sum(widths) == pytest.approx(inner)
        for (name, value, _), w in zip(fr, widths):
            assert max(text_width(name, "r", 13), text_width(value, "b", 13)) <= w - 18, (b, name)


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("b", ["c", "d", "e", "f"])
def test_each_models_figure_has_its_own_place_on_the_card(built, b, lang):
    """The dot and the first word of every model, left to right, inside the
    card and clear of the model before it."""
    x = built(b, lang)
    cards = [p for p in x.drawn[0] if p["t"] == "rect" and p["h"] > 200 and p["w"] < 600]
    for box, card in zip(cards, x.overview.data["cards"]):
        dots = [p["cx"] for p in x.drawn[0] if p["t"] == "circle" and p["fill"] in {e[2] for e in card["engines"]}
                and box["x"] < p["cx"] < box["x"] + box["w"] and p["cy"] < box["y"] + box["h"]]
        assert len(dots) == len(card["engines"]) and dots == sorted(set(dots)), (card["name"], dots)
        starts = [*dots, box["x"] + box["w"] - PAD]
        for (name, value, _), a, z in zip(card["engines"], starts, starts[1:]):
            longest = max((*name.split(), value), key=lambda s: text_width(s, "b", 13))
            assert a + text_width(longest, "r", 13) < z, (card["name"], name)


def test_names_too_long_for_the_card_share_it_equally():
    long = [("A model with a very long name indeed", "+1.23M", "#000000")] * 3
    assert draw_appendix._engine_widths(long, 340.0) == [340.0 / 3] * 3


# ------------------------------------------------- cases no sample shows

def test_a_slide_with_flags_but_no_d_says_nothing_about_d(built):
    """Business D with display at C: moves are still flagged as beyond
    observed spend, and none of them is a D."""
    f = copy.copy(built("d").f)
    f.grade = {**f.grade, "display": "C"}
    s = appendix.scenarios_overview(f)
    assert {mv[3] for _, mv in _moves(s)} == {None, "beyond observed spend"}
    assert MOVES_D["en"] not in s.footnotes[0] and NOTE["en"] in s.footnotes[0]


def test_two_flags_on_a_short_name_take_a_line_each():
    """"TV +50%" alone on its card leaves room beside it for one flag."""
    c = Canvas()
    draw_appendix._moves(c, 0, 0, 434, [["TV", "+50%", "good", "beyond observed spend", "C: at most 5% a quarter"]])
    first, second = _boxes(c.prims)
    assert (first[0], second[0]) == ("C: at most 5% a quarter", "beyond observed spend")
    assert second[4] >= first[4] + first[6]
