"""Page catalog for the test UI (offline)."""
import json

import fixtures
import ontotek_ui as ui


def _movies_raw():
    raw = fixtures.small_ontology()
    dims = raw["dimensions"]
    for did, name, values in [
        ("DIM_TITLE_KIND", "title kind", ["movie", "show"]),
        ("DIM_ORIGINAL_LANGUAGE", "original language", ["en", "hi", "te"]),
    ]:
        dims[did] = fixtures._dim(name, "Movies", values, table="tamasha_title_global")
    raw["metrics"]["METRIC_ACTIVE_MOVIES"] = fixtures._metric("active movies", "Movies", table="tamasha_title_global")
    return raw


def test_examples_only_when_their_terms_exist(use_ontology):
    catalog = ui.ui_catalog(use_ontology(_movies_raw()))
    movies = catalog["examples"]["Movies"]
    assert "Count movies by genre and language" in movies
    # needs DIM_COUNTRY / DIM_SCREEN_TYPE / DIM_MOVIE_TITLE, which this snapshot lacks
    assert "List horror movies in theaters in India" not in movies
    assert catalog["examples"]["Equities"] == [  # no close-price metric in this snapshot
        "List symbols with Large Market Cap", "List tickers where beta > 1.5 and alpha < -10"]


def test_catalog_shape_and_value_cap(use_ontology, monkeypatch):
    monkeypatch.setattr(ui, "UI_MAX_VALUES_PER_DIM", 2)
    catalog = ui.ui_catalog(use_ontology(fixtures.small_ontology()))
    assert catalog["domains"] == ["Equities", "Movies"]
    alpha = catalog["terms"]["METRIC_AVG_ALPHA"]
    assert alpha["kind"] == "metric" and alpha["member"].endswith(".avgAlpha")
    cap = catalog["terms"]["DIM_MARKET_CAP"]
    assert cap["values"] == ["3.MIDCAP", "4.LARGECAP"] and cap["values_truncated"] is True


def test_page_cannot_be_broken_by_a_value(use_ontology):
    raw = fixtures.small_ontology()
    raw["dimensions"]["DIM_GENRE"]["allowed_values"].append("</script><script>alert(1)</script>")
    use_ontology(raw)
    page = ui.render_page()
    script = page.split("<script>", 1)[1]
    assert script.count("</script>") == 1  # only the real closing tag
    catalog = json.loads(script.split("let CATALOG = ", 1)[1].split(";\nconst $", 1)[0])
    assert "</script><script>alert(1)</script>" in catalog["terms"]["DIM_GENRE"]["values"]


def test_page_carries_domain_and_region_defaults(use_ontology):
    catalog = ui.ui_catalog(use_ontology(fixtures.small_ontology()))
    assert catalog["default_domain"] == "Movies" and catalog["default_region"] == "IN"
    assert 'id="region-select"' in ui.render_page()
