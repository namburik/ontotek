"""The real policy file, its validation, and its enforcement in the server (offline)."""
import ast
import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import fixtures
import ontotek_agent as agent
import server
from app.access_policy import DEFAULT_PATH, PolicyError, load_policy, parse_policy

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data():
    return yaml.safe_load(DEFAULT_PATH.read_text())


@pytest.fixture
def cube(monkeypatch):
    """Fake Cube: set cube.rows; cube.query is the last query sent, or None."""
    state = SimpleNamespace(rows=[{"x": 1}], query=None)

    def fake_get(url, params, headers, timeout):
        state.query = json.loads(params["query"])
        return SimpleNamespace(status_code=200, json=lambda: {"data": state.rows})

    monkeypatch.setattr(server.requests, "get", fake_get)
    return state


def _set_policy(monkeypatch, **changes):
    monkeypatch.setattr(server, "POLICY", dataclasses.replace(server.POLICY, **changes))


def _run(metrics=(), dimensions=(), filters=()):
    return server.compile_and_execute_intent(json.dumps(
        {"metrics": list(metrics), "dimensions": list(dimensions), "filters": list(filters)}))


# --- the real file -----------------------------------------------------------

def test_real_policy_is_valid():
    policy = load_policy(DEFAULT_PATH)
    assert policy.domains == {"Movies", "Equities"}
    assert (policy.default_domain, policy.default_region, policy.region_dimension) == ("Movies", "IN", "DIM_COUNTRY")


def test_real_policy_matches_cube_tables():
    """globals.py runs inside Cube's container and can't import the policy, so
    its table list is a second copy. This keeps the two equal."""
    found = {}
    for node in ast.parse((ROOT / "loader/cube/model/globals.py").read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("SOURCES", "TABLES"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    cube_tables = {found["SOURCES"][key]: set(tables) for key, tables in found["TABLES"].items()}
    assert load_policy(DEFAULT_PATH).sources == cube_tables


# --- validation fails closed -------------------------------------------------

@pytest.mark.parametrize("path, value", [
    (("default",), "allow"),
    (("version",), 2),
    (("domains",), []),
    (("domains",), "Movies"),
    (("typo",), []),
    (("sources",), []),
    (("blocked_columns",), None),
    (("blocked_columns",), ["tamasha_title_global.description"]),  # not the full name
    (("filters", "category"), ["equals", "contains"]),
    (("filters", "free_text"), ["equals"]),
    (("group_by", "multi_value"), "allow"),
    (("limits", "max_rows"), 0),
    (("limits", "max_rows"), True),
    (("limits", "max_rows"), 50000),
    (("defaults", "domain"), "Finance"),
    (("defaults", "region"), False),  # unquoted NO (Norway) in YAML
])
def test_invalid_policy_rejected(data, path, value):
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(PolicyError):
        parse_policy(data)


def test_every_key_is_required(data):
    for key in data:
        partial = copy.deepcopy(data)
        del partial[key]
        with pytest.raises(PolicyError):
            parse_policy(partial)


@pytest.mark.parametrize("text", [None, "", "domains: ["])
def test_missing_empty_or_broken_file_rejected(tmp_path, text):
    path = tmp_path / "policy.yaml"
    if text is not None:
        path.write_text(text)
    with pytest.raises(PolicyError):
        load_policy(path)


# --- enforcement: which terms are usable -------------------------------------

@pytest.mark.parametrize("change", [
    {"domain": "Finance"}, {"domain": None}, {"source": "sifttek.sifttek.public"},
    {"source": None}, {"table": "accounts"},
])
def test_term_outside_policy_is_hidden_and_refused(use_ontology, cube, change):
    raw = fixtures.small_ontology()
    raw["metrics"]["METRIC_AVG_BETA"].update(change)
    onto = use_ontology(raw)
    assert "METRIC_AVG_BETA" not in onto["metrics"] and "METRIC_AVG_ALPHA" in onto["metrics"]
    assert "not permitted" in _run(metrics=["METRIC_AVG_BETA"])
    assert "unknown filter field" in _run(
        metrics=["METRIC_AVG_ALPHA"],
        filters=[{"dimension": "METRIC_AVG_BETA", "operator": "gt", "value": "1"}])
    assert cube.query is None


def test_blocked_column_hidden_everywhere(use_ontology, monkeypatch):
    _set_policy(monkeypatch, blocked_columns=frozenset({"mltek_alpha.mltek.alpha.stock_features.symbol"}))
    raw = fixtures.small_ontology()
    raw["metrics"]["METRIC_AVG_ALPHA"]["relations"] = {
        "relatedTo": [{"id": "DIM_TICKER_SYMBOL", "name": "ticker symbol"}],
        "broader": [{"id": "DIM_CONCEPT", "name": "a concept"}], "broader_chain": ["DIM_CONCEPT"]}
    onto = use_ontology(raw)
    assert "DIM_TICKER_SYMBOL" not in onto["dimensions"]
    assert set(onto["metrics"]["METRIC_AVG_ALPHA"]["relations"]) == {"broader", "broader_chain"}
    prompt, _, _ = agent._plan_prompt("ticker symbol alpha", onto, "Equities")
    assert "ticker symbol" not in prompt.split("Rules:")[0]


def test_unknown_id_fails_instead_of_being_dropped(cube):
    assert "METRIC_NOPE" in _run(metrics=["METRIC_AVG_ALPHA", "METRIC_NOPE"])
    assert "DIM_NOPE" in _run(metrics=["METRIC_AVG_ALPHA"], dimensions=["DIM_NOPE"])
    assert cube.query is None


# --- enforcement: operators, free text, row limit ----------------------------

def test_operators_follow_policy(cube, monkeypatch):
    intent = {"metrics": ["METRIC_AVG_ALPHA"],
              "filters": [{"dimension": "METRIC_AVG_ALPHA", "operator": "gt", "value": "1"}]}
    assert json.loads(_run(**intent))["status"] == "SUCCESS"
    _set_policy(monkeypatch, filters={**server.POLICY.filters, "metric": ("lt",)})
    assert "unsupported filter operator" in _run(**intent)
    assert "not allowed" in _run(metrics=["METRIC_AVG_ALPHA"], filters=[
        {"dimension": "DIM_MARKET_CAP", "operator": "ne", "value": "4.LARGECAP"}])


def test_free_text_display_follows_policy(use_ontology, cube, monkeypatch):
    raw = fixtures.small_ontology()
    raw["dimensions"]["DIM_DESCRIPTION"] = fixtures._dim("description", "Equities", [], display_only=True)
    use_ontology(raw)
    assert json.loads(_run(dimensions=["DIM_DESCRIPTION"]))["status"] == "SUCCESS"
    _set_policy(monkeypatch, group_by={"multi_value": "deny", "free_text": "deny"})
    assert "free text" in _run(dimensions=["DIM_DESCRIPTION"])


@pytest.mark.parametrize("available, returned, cut", [(3, 3, False), (4, 3, True)])
def test_row_limit(cube, monkeypatch, available, returned, cut):
    _set_policy(monkeypatch, max_rows=3)
    cube.rows = [{"x": i} for i in range(available)]
    result = json.loads(_run(dimensions=["DIM_TICKER_SYMBOL"]))
    assert cube.query["limit"] == 4
    assert result["row_count"] == len(result["data"]) == returned
    assert result.get("row_limit_reached", False) is cut


def test_answer_says_when_results_were_cut(monkeypatch):
    llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="Here they are."))
    monkeypatch.setattr(agent, "_base_llm", lambda **kw: llm)
    result = {"status": "SUCCESS", "data": [{"x": 1}], "row_count": 1}
    assert agent.synthesize_answer("q", result) == "Here they are."
    assert "there are more" in agent.synthesize_answer("q", {**result, "row_limit_reached": True})
