"""The data check's rules on what is inside a weekly file: weeks of spend or
revenue far from the rest, spend that stops and starts, and units that don't
add up. Every rule is compared with its text (content_rules) on generated
series, and each message is held to the wording I approved."""

import json
import math
from pathlib import Path

import pytest

pytest.importorskip("pandas")

import pandas as pd

import content_rules as rules
from rapid_mmm import data_check, i18n
from rapid_mmm.diagnose import anomaly_report, checks, contents, diagnose

WEEKS = [str(d.date()) for d in pd.date_range("2023-01-02", periods=160, freq="7D")]
DATA = Path(__file__).resolve().parents[1] / "data"


def steady(n=120, level=1000.0, every=1):
    """Spend that moves a little each week, on air one week in ``every``."""
    return [level + 10 * (i * 7 % 11) if i % every == 0 else 0.0 for i in range(n)]


def file(folder, series, **config):
    """A weekly file and its config. ``series``: {region or None: {column: values}}."""
    rows = [{**({"geo": g} if g else {}), "date": WEEKS[i], **{c: v[i] for c, v in cols.items()}}
            for g, cols in series.items() for i in range(len(next(iter(cols.values()))))]
    pd.DataFrame(rows).to_csv(folder / "weekly.csv", index=False)
    cols = [c for c in next(iter(series.values())) if c.endswith("_spend")]
    cfg = {"csv_path": "weekly.csv", "date_column": "date", "target_column": "revenue", "currency": "USD",
           "geo_column": None if None in series else "geo", "control_columns": [],
           "channel_columns": {c: c.removesuffix("_spend") for c in cols}, **config}
    (folder / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
    return folder / "c.json"


def one(n=120, **columns):
    return {None: {"revenue": steady(n, 50_000.0), "tv_spend": steady(n), "search_spend": steady(n), **columns}}


def found(folder, series, check, **config):
    c = {c["check"]: c for c in diagnose(file(folder, series, **config))["checks"]}
    assert "contents.units" in c, [x["finding"] for x in c.values() if x["status"] == "block"]
    return c[check]


def put(values, **weeks):
    """The series with some weeks changed: ``w12=5000``."""
    out = list(values)
    for w, v in weeks.items():
        out[int(w[1:])] = v
    return out


# ------------------------------------------------------- what stops a fit

def refusal(path, engine="hb", skip=None):
    with pytest.raises(Exception) as e:
        data_check.before_fit(path, json.loads(path.read_text(encoding="utf-8")) | {
            "csv_path": str(path.parent / "weekly.csv")}, extra=engine, command="rapid-mmm fit", skip=skip)
    return e.value


def test_the_refusal_of_a_week_of_spend(tmp_path):
    series = {g: {"revenue": steady(level=50_000.0), "social_spend": steady()} for g in ("Atlantic", "Prairies")}
    series["Atlantic"]["social_spend"][61] = 5_145_330
    got = refusal(file(tmp_path, series))
    assert got.what == (f"{tmp_path / 'weekly.csv'}: the social_spend column has 5,145,330 in geo 'Atlantic' on "
                        "2024-03-04 (row 63), more than all its other weeks there put together.")
    assert got.why == ("a figure this large is usually a typing or units mistake, and it would decide the channel's "
                       "return by itself.")
    assert got.next_step == ('correct the figure and run this again. If the spend is real, add --skip-check '
                             '"<reason>". The reason is saved with the model and shown in its report and dashboard.')
    assert refusal(tmp_path / "c.json", "arima").next_step.endswith("The reason is saved with the benchmark.")


def test_the_refusal_of_a_week_of_revenue(tmp_path):
    path = file(tmp_path, one(revenue=put(steady(level=50_000.0), w61=91_204_118)))
    for skip in (None, "it was real"):                      # nothing gets past it
        got = refusal(path, skip=skip)
        assert got.what == (f"{tmp_path / 'weekly.csv'}: the revenue column has 91,204,118 on 2024-03-04 (row 63), "
                            "more than all its other weeks put together.")
        assert got.why == "the model would mostly describe that one week."
        assert got.next_step == ("correct the figure and run this again. If it is real, start the data after that week, "
                                 "or end it before.")


def test_two_problems_are_told_together(tmp_path):
    n = 40
    path = file(tmp_path, one(n, tv_spend=put(steady(n), w9=10**6)))
    got = refusal(path)
    assert "40 weeks of history" in got.what and "The tv_spend column has 1,000,000 on 2023-03-06" in got.what
    assert "To fit anyway, add --skip-check" in got.next_step
    file(tmp_path, one(n, tv_spend=put(steady(n), w9=10**6), revenue=put(steady(n), w9=10**8)))
    got = refusal(path, skip="a launch")
    assert "The revenue column has 100,000,000" in got.what and "--skip-check" not in got.next_step


def test_a_blank_cell_doesnt_hide_a_week_of_revenue(tmp_path):
    path = file(tmp_path, one(revenue=put(steady(), w61=10**9), tv_spend=put(steady(), w5=None)))
    got = refusal(path)
    assert "the tv_spend column" in got.what and "(row 7, " in got.what and "The revenue column has" in got.what


@pytest.mark.parametrize("engine", ["hb", "pymc", "meridian", "robyn", "arima"])
def test_a_burst_of_spend_can_be_fitted_with_a_reason(tmp_path, engine, capsys):
    series = {g: {"revenue": steady(level=50_000.0), "tv_spend": steady()} for g in ("Atlantic", "Prairies")}
    series["Atlantic"]["tv_spend"][61] = 5_145_330
    path = file(tmp_path, series)
    config = json.loads(path.read_text(encoding="utf-8")) | {"csv_path": str(tmp_path / "weekly.csv")}
    record = data_check.before_fit(path, config, extra=engine, command="c", skip="launch burst")
    assert "5,145,330" in capsys.readouterr().out           # on the screen, and in no file:
    assert record == {
        "reason": "launch burst",
        "findings": ["The tv_spend column has a week in geo 'Atlantic' (2024-03-04, row 63) that is more than all its "
                     "other weeks there put together."],
        "problems": [{"code": "spend_spike", "channels": ["tv"], "series": [["tv", "Atlantic"]]}]}


def test_what_the_report_and_dashboard_say():
    def said(*series, lang="en"):
        record = {"reason": "launch burst", "problems": [{"code": "spend_spike", "channels": [], "series": series}]}
        with i18n.use(lang):
            text = str(data_check.sentence(record, None, {"tv": "TV", "olv": "online video"}, str.title))
        text = text.replace("\u202f", " ").replace("\xa0", " ")
        return text.split("data: " if lang == "en" else "données : ")[1].split(". R")[0]
    assert said(["tv", "atlantic"]) == "TV spend in Atlantic, where one week is larger than all the others put together"
    assert said(["tv", None]) == "TV spend, where one week is larger than all the others put together"
    assert said(["tv", "atlantic"], ["olv", None]) == ("TV spend in Atlantic and online video spend, where one week is "
                                                       "larger than all the others put together")
    assert said(["tv", "atlantic"], lang="fr") == ("dépenses TV (région : Atlantic), où une semaine dépasse le total de "
                                                   "toutes les autres")
    assert said(["tv", None], lang="fr") == "dépenses TV, où une semaine dépasse le total de toutes les autres"


CREATIVES = {"tv_a_spend": "tv", "tv_b_spend": "tv", "search_spend": "search"}


def creatives(a=40_000.0, b=10.0, **weeks):
    """TV in two columns, the second with some weeks changed."""
    return {g: {"revenue": [500_000.0] * 120, "tv_a_spend": [a] * 120, "search_spend": steady(),
                "tv_b_spend": put([b] * 120, **(weeks if g == "Atlantic" else {}))} for g in ("Atlantic", "Prairies")}


def test_a_small_creatives_burst_is_only_a_warning(tmp_path):
    """More than all its own other weeks (1,190), and nothing beside the channel's."""
    c = {c["check"]: c for c in diagnose(file(tmp_path, creatives(w30=40_000.0), channel_columns=CREATIVES))["checks"]}
    assert c["structure.spend_spike"]["status"] == "pass"
    assert (c["contents.spend"]["status"], c["contents.spend"]["finding"]) == ("warn", (
        "Spend far above its own history: tv_b_spend 40,000 in Atlantic on 2023-07-31 (row 32), 4,000 times its usual "
        "high. Check for a typing mistake; if it's real, nothing needs changing."))


def test_a_typo_in_one_creative_stops_the_fit(tmp_path):
    path = file(tmp_path, creatives(w30=5_145_330.0), channel_columns=CREATIVES)
    got = refusal(path)
    assert got.what.endswith("weekly.csv: the tv channel's spend adds up to 5,185,330 (5,145,330 of it in tv_b_spend) in "
                             "geo 'Atlantic' on 2023-07-31 (row 32), more than all its other weeks there put together.")
    config = json.loads(path.read_text(encoding="utf-8")) | {"csv_path": str(tmp_path / "weekly.csv")}
    record = data_check.before_fit(path, config, extra="hb", command="c", skip="launch burst")
    assert record["findings"] == ["The tv channel's spend has a week in geo 'Atlantic' (2023-07-31, row 32) that is more "
                                  "than all its other weeks there put together (largest column: tv_b_spend)."]
    assert record["problems"] == [{"code": "spend_spike", "channels": ["tv"], "series": [["tv", "Atlantic"]]}]


def test_the_limits_of_the_two_rules_that_stop_a_fit():
    def is_spike(v):
        return contents._over_the_rest(pd.Series(v, dtype=float).to_numpy()) is not None
    assert not is_spike([1.0] * 8 + [8.0]) and is_spike([1.0] * 8 + [8.01])
    assert not is_spike([1.0] * 7 + [0.0] * 30 + [900.0])   # 7 other weeks of spend say too little


def test_a_blank_cell_doesnt_hide_a_typo_in_another_creative(tmp_path):
    series = creatives(w30=5_145_330.0)
    series["Atlantic"]["tv_a_spend"][30] = None
    c = {c["check"]: c for c in diagnose(file(tmp_path, series, channel_columns=CREATIVES))["checks"]}
    assert c["structure.values"]["status"] == c["structure.spend_spike"]["status"] == "block"


@pytest.mark.parametrize("name", ["tv", "tv_a_spend", "tv_b_spend", "search_spend"])
def test_a_channel_can_have_the_name_of_a_column(tmp_path, name):
    """The channel's total took the column's place in the table, so the
    column's own figures were read as the total and counted twice."""
    def said(name, **weeks):
        channels = {"tv_a_spend": name, "tv_b_spend": name, "search_spend": "search"}
        series = creatives(a=100.0, b=0.0, **weeks)
        series["Atlantic"] = series.pop("Atlantic")         # last in the file
        path = file(tmp_path, series, channel_columns=channels)
        panel = checks.load(path)
        assert panel.df["search"].tolist() == pd.read_csv(tmp_path / "weekly.csv")["search_spend"].tolist()
        return {c["check"]: (c["status"], c["finding"].replace(f"the {name} channel", "the X channel").replace(
            f"The {name} channel", "The X channel")) for c in [*contents.blocking(panel), contents.spend(panel)]}
    assert said(name, w30=7000.0)["structure.spend_spike"][0] == "pass"         # 7,100 against 11,900
    assert said(name, w30=20_000.0)["structure.spend_spike"] == ("block", (
        "The X channel's spend adds up to 20,100 (20,000 of it in tv_b_spend) in geo 'Atlantic' on 2023-07-31 (row 152), more "
        "than all its other weeks there put together."))
    steady_b = dict.fromkeys((f"w{i}" for i in range(120)), 100.0)
    assert said(name, **steady_b | {"w30": 900.0})["contents.spend"] == ("warn", (
        "Spend far above its own history: tv_b_spend 900 in Atlantic on 2023-07-31 (row 152), 9 times its usual high. Check "
        "for a typing mistake; if it's real, nothing needs changing."))


# --------------------------------------------------------- what only warns

def test_spend_far_above_its_own_history(tmp_path):
    series = {g: {"revenue": steady(level=50_000.0), "social_spend": [1000.0] * 120} for g in ("Atlantic", "Prairies")}
    series["Atlantic"]["social_spend"][61] = 9000.0
    c = found(tmp_path, series, "contents.spend")
    assert (c["status"], c["finding"]) == ("warn", (
        "Spend far above its own history: social_spend 9,000 in Atlantic on 2024-03-04 (row 63), 9 times its usual high. "
        "Check for a typing mistake; if it's real, nothing needs changing."))
    series["Atlantic"]["social_spend"][61] = 5000.0         # 5 times isn't over 5 times
    assert found(tmp_path, series, "contents.spend")["status"] == "pass"
    for others, status in ((8, "warn"), (7, "pass")):       # 7 other weeks of spend say too little
        tv = [6000.0] + [1000.0] * others + [0.0] * (119 - others)
        assert found(tmp_path, one(tv_spend=tv), "contents.spend")["status"] == status


def test_a_long_list_is_cut_and_the_details_keep_it_all(tmp_path):
    c = found(tmp_path, {f"r{g}": {"revenue": steady(level=50_000.0), "tv_spend": put([1000.0] * 120, w5=6000.0 + g)}
                         for g in range(7)}, "contents.spend")
    assert c["finding"].count("times its usual high") == 5 and "; and 2 more. Check" in c["finding"]
    assert len(c["details"]["weeks"]) == 7


def test_a_week_of_revenue_far_from_the_ones_around_it(tmp_path):
    revenue = [1_000_000.0 + 1000 * (i % 3) for i in range(120)]
    said = "revenue 2,300,000 on 2024-03-04 (row 63), 2.3 times the weeks around it"
    c = found(tmp_path, one(revenue=put(revenue, w61=2_300_000)), "contents.outcome")
    assert (c["status"], c["finding"]) == (
        "warn", f"Weeks far from the ones around them: {said}. Check them against the business's records.")
    c = found(tmp_path, one(80, revenue=put(revenue[:80], w61=2_300_000)), "contents.outcome")
    assert c["finding"].endswith("records. With under two years of data, a yearly peak can't be told from a mistake.")
    # The same season the year before moved as much as half of it, a week off.
    c = found(tmp_path, one(revenue=put(revenue, w61=2_300_000, w8=1_600_000)), "contents.outcome")
    assert c["status"] == "pass"
    c = found(tmp_path, one(revenue=put(revenue, w61=2_300_000, w8=1_400_000)), "contents.outcome")
    assert "2,300,000" in c["finding"]
    c = found(tmp_path, one(revenue=put(revenue, w61=2_300_000, w8=400_000)), "contents.outcome")
    assert "2,300,000" in c["finding"] and "400,000 on" in c["finding"]     # the other way isn't a season


def test_one_series_isnt_compared_with_other_regions(tmp_path):
    """The file with one region is the same case. A test design still hears
    that the check that compares regions didn't run."""
    for series in (one(), {"Atlantic": one()[None]}):
        path = file(tmp_path, series)
        c = {c["check"]: c for c in diagnose(path)["checks"]}
        assert c["contents.outcome"]["status"] == "pass" and c["anomalies"]["status"] == "not applicable"
        assert "contents.outcome" in c["anomalies"]["finding"]
        assert anomaly_report(path)["ran"] is False
    two = {g: one()[None] for g in ("Atlantic", "Prairies")}
    c = {c["check"]: c for c in diagnose(file(tmp_path, two))["checks"]}
    assert "contents.outcome" not in c and c["anomalies"]["details"]["ran"] is True


def test_weeks_of_no_spend_inside_a_flight(tmp_path):
    series = {g: one()[None] for g in ("Atlantic", "Prairies")}
    off = {f"w{i}": 0.0 for i in range(61, 67)}
    series["Atlantic"] = {**series["Atlantic"], "search_spend": put(steady(), **off)}
    c = found(tmp_path, series, "contents.zero_runs")
    assert (c["status"], c["finding"]) == ("warn", (
        "Zero spend inside a channel that is otherwise nearly always on: Search in Atlantic, 6 weeks from 2024-03-04. If "
        "the figures are missing, fill them in; if it was a pause or a test, nothing needs changing."))
    series["Atlantic"]["search_spend"] = put(steady(), w61=0.0, w62=0.0, w63=0.0)
    assert found(tmp_path, series, "contents.zero_runs")["status"] == "pass"
    series["Atlantic"]["search_spend"] = put(steady(every=2), **off)        # a channel that comes and goes
    assert found(tmp_path, series, "contents.zero_runs")["status"] == "pass"
    for other, status in ((3, "pass"), (2, "warn")):        # over twice its longest other pause, not twice
        series["Atlantic"]["search_spend"] = put(steady(), **off, **{f"w{i}": 0.0 for i in range(20, 20 + other)})
        assert found(tmp_path, series, "contents.zero_runs")["status"] == status
    # On air in 80 of the 100 other weeks, with pauses of one week, then in 79.
    weeks = [1000.0, 1000.0, 1000.0, 1000.0, 0.0] * 19 + [1000.0, 1000.0, 1000.0, 0.0, 1000.0]
    for v, status in ((weeks, "warn"), (put(weeks, w1=0.0), "pass")):
        assert (len(v), sum(x > 0 for x in v)) == (100, 80 if status == "warn" else 79)
        series["Atlantic"]["search_spend"] = v[:52] + [0.0] * 5 + v[52:] + [0.0] * 15
        assert found(tmp_path, series, "contents.zero_runs")["status"] == status


# The data I call clean. Sample A has no weekly file. What each warns about
# is listed in docs/DECISIONS.md.
CLEAN = {"hb/hb_config": {"contents.spend"}, "business_c/diagnosis/config": set(), "business_d/diagnosis/config": set(),
         "business_e/diagnosis/config": {"contents.spend"}, "business_f/diagnosis/config": set()}


@pytest.mark.parametrize("name", CLEAN)
def test_the_clean_samples(name):
    panel = checks.load(DATA / f"{name}.json", readiness=False)
    added = checks.Panel(df=panel.df.groupby(panel.date, as_index=False)[
        list(dict.fromkeys([panel.outcome, *panel.channels, *sum(panel.members.values(), [])]))].sum().assign(geo="all"),
        date=panel.date, geo="geo", outcome=panel.outcome, channels=panel.channels, controls=[], members=panel.members)
    assert added.national and not panel.national
    for p, expected in ((panel, CLEAN[name]), (added, {"contents.outcome"} if "business_e" in name else set())):
        structure = checks.structure(p)
        assert not [c for c in structure if c["status"] == "block"]
        assert {c["check"] for c in checks.contents_check(p, structure) if c["status"] == "warn"} == expected


def test_a_channel_that_starts_or_stops_abruptly(tmp_path):
    def said(tv):
        c = found(tmp_path, one(tv_spend=tv), "contents.starts_and_stops")
        return c["status"], c["finding"]
    late, early = [0.0] * 20 + steady(100), steady(100) + [0.0] * 20
    assert said(late) == ("warn", (
        "TV starts abruptly on 2023-05-22, after 20 weeks with no spend. If it ran before then, add the missing spend; if "
        "it was new, its return rests on the weeks since."))
    assert said(early) == ("warn", (
        "TV stops abruptly after 2024-11-25, with 20 weeks of no spend to the end of the file. If it kept running, add the "
        "missing spend; if it stopped, nothing needs changing."))
    assert said([0.0] * 12 + steady(108))[0] == "pass" and said([0.0] * 13 + steady(107))[0] == "warn"
    half = [0.0] * 20 + [500.0] * 4 + [1000.0] * 96         # its first 4 weeks at half its usual, then under half
    assert said(half)[0] == "warn" and said(put(half, w20=499.0))[0] == "pass"
    assert said(put(late, w20=100.0, w21=200.0, w22=300.0, w23=400.0))[0] == "pass"     # it grew into it
    assert said(put(late, **{f"w{i}": 0.0 for i in range(60, 70)}))[0] == "pass"        # it pauses for 10 weeks anyway


def test_a_channel_dark_for_half_a_year_is_named_once(tmp_path):
    tv = [0.0] * 30 + steady(90)
    c = {c["check"]: c for c in diagnose(file(tmp_path, one(tv_spend=tv)))["checks"]}
    assert "TV spends nothing for 30 weeks" in c["structure.zero_spend"]["finding"]
    assert c["contents.starts_and_stops"]["status"] == "pass"
    c = {c["check"]: c for c in diagnose(file(tmp_path, one(tv_spend=put(steady(), **{f"w{i}": 0.0 for i in range(
        40, 70)}))))["checks"]}
    assert "TV spends nothing for 30 weeks" in c["structure.zero_spend"]["finding"]
    assert c["contents.zero_runs"]["status"] == "pass"


def test_units_that_dont_add_up(tmp_path):
    def said(total, outcome="revenue", **config):
        series = {None: {outcome: [total / 120] * 120, "tv_spend": [1000.0] * 120}}
        c = found(tmp_path, series, "contents.units", target_column=outcome, **config)
        return c["finding"] if c["status"] == "warn" else c["status"]
    assert said(60_000) == ("Units: revenue adds up to 60,000 and media spend to 120,000, so the outcome is less than the "
                            "spend. Check that both are in the same units, and that revenue is money rather than a count.")
    assert said(60_000, "sales") == (
        "Units: sales adds up to 60,000 and media spend to 120,000, so the outcome is less than the spend. If sales is "
        "money, check that both are in the same units. If it is a count, nothing needs changing.")
    assert said(4300 * 120_000) == ("Units: revenue is 4,300 times the media spend. Check whether spend is in thousands, or "
                                    "holds clicks or impressions.")
    assert said(25 * 120_000, "orders") == ("Units: orders adds up to 25 for every 1 of media spend. Check whether orders "
                                            "is money rather than a count.")
    assert said(120_000) == said(1000 * 120_000) == said(10 * 120_000, "orders") == said(60_000, "orders") == "pass"


def test_meridians_kpi_type_says_what_an_unclear_name_doesnt(tmp_path):
    def said(kpi_type, total, kpi="kpi"):
        path = file(tmp_path, {None: {kpi: [total / 120] * 120, "tv_spend": [1000.0] * 120}})
        path.write_text(json.dumps({
            "csv_path": "weekly.csv", "kpi_type": kpi_type, "currency": "USD", "media_spend_to_channel": {"tv_spend": "tv"},
            "coord_to_columns": {"time": "date", "kpi": kpi, "media_spend": ["tv_spend"]}}), encoding="utf-8")
        return {c["check"]: c["finding"] for c in diagnose(path)["checks"]}["contents.units"]
    assert "kpi adds up to 25 for every 1" in said("non_revenue", 25 * 120_000)
    assert "kpi adds up to 25 for every 1" in said("non-revenue", 25 * 120_000)     # init's spelling before 0.12.4
    assert "and that kpi is money rather than a count" in said("revenue", 60_000)
    assert not said("non_revenue", 60_000).startswith("Units")
    assert "orders adds up to 25 for every 1" in said("revenue", 25 * 120_000, "orders")     # a clear name goes first


SAID = ("Note: the data check warns: Spend far above its own history: tv_spend {} on {}, {} times its usual high. Check "
        "for a typing mistake; if it's real, nothing needs changing. The fit goes on.\n")


def before_fit(path, engine="hb", skip=None):
    config = json.loads(path.read_text(encoding="utf-8")) | {"csv_path": str(path.parent / "weekly.csv")}
    return data_check.before_fit(path, config, extra=engine, command="c", skip=skip)


@pytest.mark.parametrize("engine", ["hb", "pymc", "meridian", "robyn", "arima"])
def test_a_fit_says_it_when_a_week_of_spend_is_far_above_the_rest(tmp_path, monkeypatch, capsys, engine):
    """That warning and no other: the rest would make a fit wait."""
    monkeypatch.setattr(contents, "warnings", lambda *a, **k: pytest.fail("a fit waits for it"))
    tv = [1000.0] * 120
    assert before_fit(file(tmp_path, one(tv_spend=tv)), engine) is None
    assert capsys.readouterr().out == ""
    assert before_fit(file(tmp_path, one(tv_spend=put(tv, w61=9000.0))), engine) is None
    assert capsys.readouterr().out == SAID.format("9,000", "2024-03-04 (row 63)", "9")


def test_a_fit_past_the_check_still_says_it(tmp_path, capsys):
    """Once: a week the reason is about is named by the note before it."""
    tv = [1000.0] * 40
    path = file(tmp_path, one(40, tv_spend=put(tv, w9=9000.0)))
    assert before_fit(path, skip="a new brand")["problems"][0]["code"] == "history"
    assert capsys.readouterr().out.endswith("\n" + SAID.format("9,000", "2023-03-06 (row 11)", "9"))
    two = {g: {"revenue": [50_000.0] * 120, "tv_spend": [1000.0] * 120} for g in ("Atlantic", "Prairies")}
    two["Atlantic"]["tv_spend"][61] = 5_145_330.0
    assert before_fit(file(tmp_path, two), skip="a burst")["problems"][0]["code"] == "spend_spike"
    assert "the data check warns" not in capsys.readouterr().out
    two["Prairies"]["tv_spend"][61] = 9000.0
    before_fit(file(tmp_path, two), skip="a burst")
    said = capsys.readouterr().out
    assert said.endswith("\n" + SAID.format("9,000 in Prairies", "2024-03-04 (row 183)", "9")) and said.count("5,145,330") == 1


def test_the_answer_is_plain_json(tmp_path):
    tv = put([0.0] * 20 + steady(100), w61=9e4, **{f"w{i}": 0.0 for i in range(90, 95)})
    json.dumps(diagnose(file(tmp_path, one(tv_spend=tv, revenue=put(steady(), w70=9000.0)))), allow_nan=False)


# ------------------------------------------------- the rules, as written

def by_rule(panel):
    """What the check names, as {rule: {(column or channel, region, week, ...)}}."""
    c = {c["check"]: c["details"] for c in [*contents.blocking(panel), *contents.warnings(
        panel, dark={ch for ch in panel.channels if rules.dark(totals(panel, ch))}, short_history=104, label=str)]}

    def weeks(check, key, what="column"):
        return {(w[what], w["region"], w["date"]) for w in c[check].get(key, [])}
    return {"spend spike": weeks("structure.spend_spike", "spikes", "channel"),
            "outcome spike": weeks("structure.outcome_spike", "spikes"),
            "spend": weeks("contents.spend", "weeks"),
            "outcome": {w["date"] for w in c.get("contents.outcome", {}).get("weeks", [])},
            "zero runs": {(r["channel"], r["region"], r["first_week"], r["weeks"])
                          for r in c["contents.zero_runs"].get("runs", [])},
            "edges": {(f["channel"], f["what"]) for f in c["contents.starts_and_stops"].get("found", [])},
            "units": "outcome_per_spend" in c["contents.units"] and contents.units(panel)["status"] == "warn"}


def totals(panel, channel):
    return [math.fsum(x) for _, x in panel.df.groupby(panel.date)[channel]]


def as_written(panel):
    regions = [(None if panel.national else g, d.sort_values(panel.date)) for g, d in panel.df.groupby(panel.geo)]
    dates = sorted(panel.df[panel.date].unique())

    def each(rule, columns):
        return {(c, g, dates[i]) for c in columns for g, d in regions for i in rule(list(d[c]))}
    light = [c for c in panel.channels if not rules.dark(totals(panel, c))]
    return {"spend spike": each(rules.spikes, panel.channels), "outcome spike": each(rules.spikes, [panel.outcome]),
            "spend": each(rules.far_above, sum(panel.members.values(), [])),
            "outcome": {dates[i] for i in rules.outliers(list(regions[0][1][panel.outcome]))} if panel.national else set(),
            "zero runs": {(c, g, dates[i], k) for c in light for g, d in regions for i, k in rules.zero_runs(list(d[c]))},
            "edges": {(c, what) for c in light for what in rules.edges(totals(panel, c))},
            "units": rules.units_off(panel.df[panel.outcome].sum(), panel.df[panel.channels].to_numpy().sum())}


def test_every_rule_is_the_one_written_down():
    hypothesis = pytest.importorskip("hypothesis")
    from hypothesis import strategies as st

    times = [0.0, 0.0, 0.0, 0.01, 0.3, 0.6, 0.65, 0.7, 1.4, 1.5, 1.6, 2.5, 4.9, 5.2, 9.0, 200.0, 200.0, 200.0, 200.0]
    seen = dict.fromkeys(("spend spike", "outcome spike", "spend", "outcome", "zero runs", "edges", "units"), 0)
    apart = {"creative": 0}                                 # one column spikes and its channel doesn't

    # Hypothesis hands out the random numbers, and the draws are made here:
    # its own lists favour small and repeated values, and some rules never fired.
    @hypothesis.settings(max_examples=300, deadline=None, derandomize=True, database=None,
                         suppress_health_check=list(hypothesis.HealthCheck))
    @hypothesis.given(st.randoms(use_true_random=True))
    def any_series(rng):
        n, every, size = rng.randint(52, 130), rng.choice([1, 1, 1, 6]), rng.choice([1.0, 40.0, 40.0, 40.0, 60_000.0])
        columns = [{"revenue": [size * 100 * rng.uniform(0.9, 1.1) for _ in range(n)],
                    "tv": [100 * rng.uniform(0.7, 1.3) * (i % every == 0) for i in range(n)]}
                   for _ in range(rng.choice([1, 2]))]
        for _ in range(rng.randint(0, 4)):
            column, weeks, by = rng.choice(["revenue", "tv", "tv"]), rng.choice([1, 1, 1, 2, 4, 6, 14, 20]), rng.choice(times)
            at = rng.choice([0, n - weeks, rng.randrange(n), rng.randrange(n)])
            for v in (c[column] for c in rng.choice([columns, columns[:1], columns[-1:]])):
                for i in range(at, min(at + weeks, n)):
                    v[i] *= by or (1e-3 if column == "revenue" else 0.0)
        missing = rng.choice([0] * 9 + [12, 14, 20])        # spend in no region, first or last weeks
        off = range(missing) if rng.random() < 0.5 else range(n - missing, n)
        columns = [{**c, "tv": [0.0 if i in off else x for i, x in enumerate(c["tv"])]} for c in columns]
        second = rng.choice([0, 300])           # the channel's other column, steady while the first moves
        columns = [{"revenue": c["revenue"], "tv_a": c["tv"], "tv_b": [float(second * (x > 0)) for x in c["tv"]],
                    "tv": [x + second * (x > 0) for x in c["tv"]]} for c in columns]
        df = pd.concat([pd.DataFrame({"geo": f"r{g}", "date": WEEKS[:n], **c}) for g, c in enumerate(columns)],
                       ignore_index=True).sample(frac=1, random_state=rng.randrange(1000)).reset_index(drop=True)
        panel = checks.Panel(df=df, date="date", geo="geo", outcome="revenue", channels=["tv"], controls=[],
                             members={"tv": ["tv_a", "tv_b"] if second else ["tv_a"]})
        if not df["tv"].sum():
            return
        got, want = by_rule(panel), as_written(panel)
        assert got == want
        for rule, hits in got.items():
            seen[rule] += bool(hits)
        apart["creative"] += any(rules.spikes(c["tv_a"]) and not rules.spikes(c["tv"]) for c in columns)
    any_series()
    counts = seen | apart                                   # each rule fired, and often enough to be compared
    assert min(counts.values()) >= 5, sorted(counts.items(), key=lambda kv: kv[1])
