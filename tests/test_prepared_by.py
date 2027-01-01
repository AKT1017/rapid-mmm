"""The cover's "prepared by" line: the name and email in ``profile.json``,
in the user folder. Without a name the cover has no such line."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("reportlab")

from rapid_mmm.errors import user_data_dir  # noqa: E402
from rapid_mmm.report import build_report, render  # noqa: E402
from rapid_mmm.report.draw import L, R, lay_out  # noqa: E402
from rapid_mmm.report.layout import text_width  # noqa: E402
from rapid_mmm.report.model import Report, texts  # noqa: E402
from test_zero_return import run_file  # noqa: E402

F_RUN = Path(__file__).resolve().parents[1] / "data" / "business_f" / "report_2026-12-23.json"
JANE = {"name": "Jane Smith", "email": "jane.smith@example.com"}


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Path:
    """Business F with its Robyn fit alone: a report that builds quickly."""
    return run_file(tmp_path_factory.mktemp("run"), {})


def save(profile) -> None:
    text = profile if isinstance(profile, str) else json.dumps(profile, ensure_ascii=False)
    (user_data_dir() / "profile.json").write_text(text, encoding="utf-8")


def cover(rep: Report) -> Report:
    """The report's cover alone, to write it quickly."""
    return Report(rep.meta, rep.slides[:1], [], rep.lang)


def drawn(rep) -> list[dict]:
    with rep.language():
        return [p for p in lay_out(rep.slides[0]) if p["t"] == "text"]


def line(rep) -> str:
    """The texts on the second line at the top right of the cover, joined."""
    ps = drawn(rep)
    y = next(p["y"] for p in ps if p["s"] in ("prepared for", "préparé pour"))
    below = [p for p in ps if y < p["y"] < y + 60]
    return " ".join(p["s"].strip() for p in below)


@pytest.mark.parametrize("profile, lang, said", [
    (JANE, "en", "prepared by Jane Smith · jane.smith@example.com"),
    (JANE, "fr", "préparé par Jane Smith · jane.smith@example.com"),
    ({"name": "Jane Smith", "email": ""}, "en", "prepared by Jane Smith"),
    ({"name": "Jane Smith"}, "fr", "préparé par Jane Smith"),
    ({"name": " Zoë\n Müller-Łuczak ", "email": None}, "en", "prepared by Zoë Müller-Łuczak"),
])
def test_the_cover_names_who_prepared_it(run, profile, lang, said):
    save(profile)
    rep = build_report(run, lang)
    assert line(rep) == said
    assert not any("prepared by" in n for n in rep.notes)


@pytest.mark.parametrize("profile", [None, {}, {"name": "", "email": "jane.smith@example.com"}, {"name": "  "},
                                     {"name": None, "email": None}])
def test_without_a_name_there_is_no_line_and_no_message(run, profile):
    if profile is not None:
        save(profile)
    rep = build_report(run)
    assert "prepared_by" not in rep.slides[0].data
    assert line(rep) == ""
    assert "jane" not in rep.to_json().lower()
    assert not any("profile" in n for n in rep.notes)


@pytest.mark.parametrize("profile", ['{"name": "Ja', "[]", '{"name": 7}', '{"name": ["Jane"]}', '"Jane"'])
def test_a_profile_that_cant_be_read_is_said_to_the_person_building_it(run, profile):
    save(profile)
    rep = build_report(run)
    assert [n for n in rep.notes if "profile" in n] == [
        'the cover has no "prepared by" line: profile.json, which holds your name, can\'t be read. '
        f"It is in {user_data_dir()}."]
    said = " ".join(map(str, texts(rep.slides[0])))
    assert line(rep) == "" and "profile" not in said


def test_a_file_saved_with_a_byte_order_mark_is_read(run):
    (user_data_dir() / "profile.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(JANE).encode())
    assert line(build_report(run)).startswith("prepared by Jane Smith")


def test_the_file_is_read_again_for_each_report(run):
    save(JANE)
    assert line(build_report(run))
    (user_data_dir() / "profile.json").unlink()
    assert line(build_report(run)) == ""


def test_nothing_else_in_the_profile_reaches_the_report(run, tmp_path):
    save({**JANE, "ai_apps": ["plantedapp"], "ai_use": "plantedsubscription", "phone": "plantedphone"})
    rep = build_report(run)
    assert "planted" not in rep.to_json()
    # The name is on the cover, and on no other slide.
    assert not any("Jane" in str(x) for s in rep.slides[1:] for x in texts(s))
    out = render(cover(rep), tmp_path, formats=("html", "pdf"))
    assert "planted" not in out["html"].read_text(encoding="utf-8")


def test_the_cover_of_a_report_with_no_passing_model_has_it_too(run, monkeypatch):
    from rapid_mmm.report import data
    from rapid_mmm.results import MMMResults
    save(JANE)
    real = MMMResults.judged_health
    monkeypatch.setattr(MMMResults, "judged_health", lambda self: {**real(self), "status": "FAIL"})
    rep = build_report(run)
    assert len(rep.slides) == 2 and data.PROFILE == "profile.json"
    assert line(rep) == "prepared by Jane Smith · jane.smith@example.com"


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_every_format_shows_it(run, tmp_path, lang):
    pytest.importorskip("pptx")
    pytest.importorskip("pypdf")
    from pptx import Presentation
    from pypdf import PdfReader
    save(JANE)
    said = {"en": "prepared by", "fr": "préparé par"}[lang]
    out = render(cover(build_report(run, lang)), tmp_path)
    html = " ".join(re.findall(r"<text[^>]*>([^<]*)</text>", out["html"].read_text(encoding="utf-8")))
    pdf = PdfReader(str(out["pdf"])).pages[0].extract_text()
    slide = " ".join(x.text_frame.text for x in Presentation(str(out["pptx"])).slides[0].shapes if x.has_text_frame)
    for text in (html, pdf, slide):
        text = " ".join(text.split())
        assert f"{said} Jane Smith · jane.smith@example.com" in text


def test_a_report_with_grades_from_three_models_has_it_too():
    save(JANE)
    rep = build_report(F_RUN)
    assert line(rep) == "prepared by Jane Smith · jane.smith@example.com"


def test_a_name_is_shown_as_typed_never_as_markup(run, tmp_path):
    save({"name": "<b>Jane</b> & Co", "email": ""})
    html = render(cover(build_report(run)), tmp_path, formats=("html",))["html"].read_text(encoding="utf-8")
    assert "&lt;b&gt;Jane&lt;/b&gt; &amp; Co" in html and "<b>Jane" not in html


def test_a_long_name_and_email_stay_inside_the_slide_and_clear_of_the_rest(run):
    save({"name": "Maria-Alexandra van der Westhuizen-Oliveira de Albuquerque",
          "email": "maria-alexandra.vanderwesthuizen-oliveira@marketing-analytics.example-agency.com"})
    rep = build_report(run, "fr")
    ps = drawn(rep)
    y = next(p["y"] for p in ps if p["s"] == "préparé pour")
    ours = [p for p in ps if y < p["y"] < y + 60]
    for p in ours:
        assert L <= p["x"] and p["x"] + text_width(p["s"], p["w"], p["size"]) <= R + 0.5
    assert min(p["y"] for p in ours) >= y + 20          # a line of its own under the client's
    agency = next(p for p in ps if p["s"] == "YOUR AGENCY")
    eyebrow = min(p["y"] - p["size"] for p in ps if p["y"] > y + 60)
    assert max(p["y"] for p in ours) < eyebrow
    if len({p["y"] for p in ours}) == 1:      # beside the agency's box, not over it
        assert min(p["x"] for p in ours) > agency["x"] + text_width(agency["s"], agency["w"], agency["size"], agency["ls"])


def test_the_space_before_the_clients_name_is_in_the_place_not_the_text(run):
    """A browser drops a space at the end of a text: the web page read
    "prepared forBusiness F"."""
    rep = build_report(run)
    ps = drawn(rep)
    label, client = (next(p for p in ps if p["s"] == s) for s in ("prepared for", "Business F"))
    gap = client["x"] - label["x"]             # the label ends at its x
    assert label["anchor"] == "end" and gap == pytest.approx(text_width(" ", "r", 16))
