"""Scale, refresh and business-context behavior of the NL -> intent agent (offline)."""
import json
from types import SimpleNamespace

import pytest

import fixtures
import ontotek_agent as agent
import server


def _enum_sizes(model):
    """Every enum length in a model's JSON schema (what Ollama compiles into a grammar)."""
    sizes = []

    def walk(node):
        if isinstance(node, dict):
            if "enum" in node:
                sizes.append(len(node["enum"]))
            if "const" in node:
                sizes.append(1)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(model.model_json_schema())
    return sizes


# --- small (demo) ontology: behavior unchanged ------------------------------

def test_small_domain_keeps_every_term():
    onto = server.get_ontology()
    metrics, dims = agent._select_candidates("anything at all", onto, "Equities")
    assert set(metrics) == {"METRIC_AVG_ALPHA", "METRIC_AVG_BETA"}
    assert set(dims) == {"DIM_MARKET_CAP", "DIM_TICKER_SYMBOL"}


def test_small_prompt_lists_values_and_business_context():
    onto = server.get_ontology()
    prompt, metric_ids, dim_ids = agent._plan_prompt("List stocks with alpha < -50", onto, "Equities")
    assert "4.LARGECAP" in prompt  # low-cardinality values still listed in full
    assert "Excess return versus the benchmark." in prompt
    assert "METRIC_BOX_OFFICE_NET" not in prompt  # other domain scoped out
    assert "METRIC_AVG_ALPHA" in metric_ids


# --- enterprise scale -------------------------------------------------------

@pytest.fixture
def big(use_ontology):
    return use_ontology(fixtures.large_ontology())


def test_candidates_bounded_and_include_named_term(big):
    question = "What is the widget return for customer Customer 004217?"
    metrics, dims = agent._select_candidates(question, big, "Equities")
    assert len(metrics) <= agent.MAX_CANDIDATES
    assert len(dims) <= agent.MAX_CANDIDATES
    assert "METRIC_ZETA_WIDGET" in metrics  # matched via synonym
    assert "DIM_CUSTOMER" in dims  # matched via a value named in the question


def test_schema_enums_bounded(big):
    question = "What is the widget return for customer Customer 004217?"
    _, metric_ids, dim_ids = agent._plan_prompt(question, big, "Equities")
    model = agent._intent_model(metric_ids, dim_ids)
    assert max(_enum_sizes(model)) <= 2 * agent.MAX_CANDIDATES


def test_prompt_within_budget_with_hints_not_full_list(big):
    question = "What is the widget return for customer Customer 004217?"
    prompt, _, _ = agent._plan_prompt(question, big, "Equities")
    assert agent._estimate_tokens(prompt) <= agent.PROMPT_TOKEN_BUDGET
    assert "Net yield on zeta widgets" in prompt
    assert "Customer 004217" in prompt
    assert "Customer 000001" not in prompt  # full 10k list never dumped
    assert "10000+ values total" in prompt


def test_budget_trims_prompt_and_schema_together(big, monkeypatch):
    monkeypatch.setattr(agent, "PROMPT_TOKEN_BUDGET", 1200)
    prompt, metric_ids, dim_ids = agent._plan_prompt("kpi attr widget", big, "Equities")
    assert agent._estimate_tokens(prompt) <= 1200 or not (metric_ids or dim_ids)
    for tid in metric_ids + dim_ids:
        assert tid in prompt
    model = agent._intent_model(metric_ids, dim_ids)
    schema = json.dumps(model.model_json_schema())
    for tid in big["metrics"]:
        if tid not in metric_ids and tid not in dim_ids:
            assert f'"{tid}"' not in schema


def test_no_domain_does_not_fall_back_to_whole_catalog(big):
    metrics, dims = agent._select_candidates("widget return", big, None)
    assert len(metrics) <= agent.MAX_CANDIDATES and len(dims) <= agent.MAX_CANDIDATES
    assert "METRIC_ZETA_WIDGET" in metrics


def test_filter_feedback_bounded(big):
    meta = big["dimensions"]["DIM_CUSTOMER"]
    text = agent._filter_feedback([("DIM_CUSTOMER", "Customr 004217", meta["allowed_values"])])
    assert "Customer 004217" in text  # close match called out
    assert len(text) < 3000
    assert "more)" in text


# --- empty candidate sets ----------------------------------------------------

def test_empty_candidates_model_is_constructible_and_forces_empty_lists():
    model = agent._intent_model((), ())
    assert model().model_dump() == {"metrics": [], "dimensions": [], "filters": []}
    with pytest.raises(Exception):
        model(metrics=["METRIC_X"])
    with pytest.raises(Exception):
        model(filters=[{"dimension": "DIM_X", "value": "y"}])


def test_metrics_only_model_still_allows_metric_filters():
    model = agent._intent_model(("METRIC_AVG_ALPHA",), ())
    intent = model(filters=[{"dimension": "METRIC_AVG_ALPHA", "operator": "lt", "value": "-50"}])
    assert intent.filters[0].operator == "lt"


# --- refresh without restart -------------------------------------------------

def test_refresh_picks_up_new_term_without_reimport(use_ontology):
    before = server.get_ontology()
    raw = fixtures.small_ontology()
    raw["metrics"]["METRIC_AVG_GAMMA"] = fixtures._metric(
        "gamma", "Equities", column="gamma", description="Convexity of option delta.")
    after = use_ontology(raw)
    assert after["version"] != before["version"]
    prompt, metric_ids, dim_ids = agent._plan_prompt("show gamma", after, "Equities")
    assert "METRIC_AVG_GAMMA" in metric_ids
    assert "Convexity of option delta." in prompt
    assert "METRIC_AVG_GAMMA" in json.dumps(agent._intent_model(metric_ids, dim_ids).model_json_schema())


def test_failed_reload_keeps_last_good_snapshot(use_ontology, loader_stub):
    good = server.get_ontology()
    loader_stub.fail = True
    with pytest.raises(RuntimeError):
        server.refresh_ontology()
    assert server.get_ontology()["version"] == good["version"]
    # Lazy (TTL) path swallows the error and keeps serving.
    assert server._STORE.refresh(raise_errors=False)["version"] == good["version"]


# --- server: truncated allowlist falls back to an existence check ------------

def _fake_cube(monkeypatch):
    captured = {}

    def fake_get(url, params, headers, timeout):
        captured["query"] = json.loads(params["query"])
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"x": 1}]})

    monkeypatch.setattr(server.requests, "get", fake_get)
    return captured


def test_truncated_dimension_uses_value_exists(big, loader_stub, monkeypatch):
    captured = _fake_cube(monkeypatch)
    intent = {"metrics": ["METRIC_ZETA_WIDGET"], "dimensions": [],
              "filters": [{"dimension": "DIM_CUSTOMER", "value": "Customer 999999"}]}
    rejected = server.compile_and_execute_intent(json.dumps(intent))
    assert "unmapped category filter value" in rejected

    loader_stub.existing_values = {"Customer 999999"}
    ok = json.loads(server.compile_and_execute_intent(json.dumps(intent)))
    assert ok["status"] == "SUCCESS"
    assert captured["query"]["filters"][0]["values"] == ["Customer 999999"]


# --- synthesis gets business names ------------------------------------------

def test_fields_context_describes_only_row_columns(big):
    widget = big["metrics"]["METRIC_ZETA_WIDGET"]["cube_measure"]
    customer = big["dimensions"]["DIM_CUSTOMER"]["cube_dimension"]
    alpha = big["metrics"]["METRIC_AVG_ALPHA"]["cube_dimension"]
    result = {
        "cube_query": {"measures": [widget], "dimensions": [customer],
                       "filters": [{"member": alpha, "operator": "lt", "values": ["-50"]}]},
        "data": [{customer: "Customer 000001", widget: 1.2}],
    }
    fields = agent._fields_context(result, big)
    assert {f["name"] for f in fields} == {"zeta widget yield", "customer"}  # filter-only alpha excluded
    assert any("excludes hedging gains" in f.get("description", "") for f in fields)


def test_description_repeating_name_is_dropped():
    meta = {"name": "average alpha", "description": "Average Alpha", "synonyms": ["alpha"]}
    assert agent._business_context(meta) == " (aka alpha)"


def test_false_empty_claim_detected():
    answer = "Based on the data provided, there are no stocks with a Large Market Cap."
    assert agent._contradicts_nonzero_row_count(answer, 32)


def test_value_hints_case_insensitive_containment():
    meta = {"allowed_values": ["Action & Adventure", "Crime", "Sci-Fi & Fantasy", "Science-Fiction", "Thriller"]}
    hints = agent._value_hints("average imdb rating for sci-fi movies", meta, [])
    assert "Sci-Fi & Fantasy" in hints
    assert "Action & Adventure" not in hints
    assert agent._value_hints("box office for Crime & Thriller movies", meta, ["Crime", "Thriller"])[:2] == ("Crime", "Thriller")


# --- value aliases (OpenMetadata "alias=Value" synonyms) + typo tolerance ---

GENRES = {
    "allowed_values": ["Action & Adventure", "Comedy", "Crime", "Romance", "Sci-Fi & Fantasy",
                       "Science-Fiction", "Thriller"],
    "value_aliases": {"sci-fi": "Science-Fiction", "scifi": "Science-Fiction",
                      "science fiction": "Science-Fiction", "love": "Romance"},
}


def test_split_value_aliases():
    import importlib.util, os, sys, types
    # The real loader needs env vars at import; exercise the pure helper by
    # loading its source with the env lookups stubbed.
    src = open(os.path.join(os.path.dirname(__file__), "..", "loader", "ontology_loader.py")).read()
    start = src.index("def _split_value_aliases")
    end = src.index("def broader_chain")
    ns = {}
    exec(src[start:end], ns)
    plain, aliases = ns["_split_value_aliases"](["genre", "sci-fi=Science-Fiction", "love = Romance", "=bad"])
    assert plain == ["genre", "=bad"]
    assert aliases == {"sci-fi": "Science-Fiction", "love": "Romance"}


@pytest.mark.parametrize("value", ["Sci-Fi", "sci-fi", "SciFi", "Scific", "science fiction"])
def test_scifi_variants_resolve_to_science_fiction(value):
    assert agent._resolve_value(value, GENRES) == "Science-Fiction"


def test_server_resolves_alias_but_not_typo():
    assert server._resolve_category_value("Sci-Fi", GENRES["allowed_values"], GENRES["value_aliases"]) == "Science-Fiction"
    assert server._resolve_category_value("Scific", GENRES["allowed_values"], GENRES["value_aliases"]) is None


def test_unrelated_word_does_not_fuzzy_match():
    assert agent._resolve_value("Documentary", GENRES) is None
    assert agent._resolve_value("Sci-Fi & Fantasy", GENRES) == "Sci-Fi & Fantasy"


def test_hints_prefer_alias_target_over_lookalikes():
    assert agent._value_hints("Movies in Scific genre", GENRES, []) == ("Science-Fiction",)
    assert agent._value_hints("List sci-fi movies", GENRES, ["Science-Fiction"]) == ("Science-Fiction",)


# --- grouping, default filters, domain-matched examples ---------------------

KIND = {"allowed_values": ["movie", "show"],
        "value_aliases": {"movie": "movie", "movies": "movie", "film": "movie", "films": "movie",
                          "shows": "show", "series": "show", "tv": "show"}}


@pytest.fixture
def movies_onto(use_ontology):
    raw = fixtures.small_ontology()
    raw["dimensions"]["DIM_GENRE"].update(allowed_values=GENRES["allowed_values"],
                                          value_aliases=GENRES["value_aliases"], multi_value=True)
    raw["dimensions"]["DIM_TITLE_KIND"] = fixtures._dim("kind", "Movies", ["movie", "show"],
                                                        table="tamasha_title_mstr", column="kind")
    raw["dimensions"]["DIM_TITLE_KIND"]["value_aliases"] = KIND["value_aliases"]
    return use_ontology(raw)


def _intent(onto, metrics, dims, filters):
    model = agent._intent_model(tuple(sorted(onto["metrics"])), tuple(sorted(onto["dimensions"])))
    return model(metrics=metrics, dimensions=dims,
                 filters=[{"dimension": d, "value": v} for d, v in filters])


def test_redundant_grouping_dropped(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], ["DIM_GENRE"], [("DIM_GENRE", "Science-Fiction")])
    assert agent._drop_redundant_grouping(i, "Movies in Scific genre", movies_onto).dimensions == []


def test_breakdown_grouping_kept(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], ["DIM_GENRE"], [("DIM_GENRE", "Crime")])
    assert agent._drop_redundant_grouping(i, "box office by genre for crime", movies_onto).dimensions == ["DIM_GENRE"]


def test_grouping_kept_when_it_would_empty_query(movies_onto):
    i = _intent(movies_onto, [], ["DIM_GENRE"], [("DIM_GENRE", "Crime")])
    assert agent._drop_redundant_grouping(i, "crime genre", movies_onto).dimensions == ["DIM_GENRE"]


def test_default_filter_added_from_alias(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], [], [("DIM_GENRE", "Science-Fiction")])
    i = agent._add_default_filters(i, "Movies in Scific genre", movies_onto, ["DIM_GENRE", "DIM_TITLE_KIND"])
    assert ("DIM_TITLE_KIND", "movie") in [(f.dimension, f.value) for f in i.filters]
    assert [f.dimension for f in i.filters].count("DIM_GENRE") == 1  # existing filter untouched


def test_default_filter_skipped_when_two_values_named(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], ["DIM_TITLE_KIND"], [])
    i = agent._add_default_filters(i, "How many shows vs movies are there?", movies_onto, ["DIM_TITLE_KIND"])
    assert i.filters == []


def test_examples_match_domain_and_candidates():
    movies_ids = {"METRIC_ACTIVE_MOVIES", "METRIC_AVG_IMDB_RATING", "DIM_GENRE", "DIM_TITLE_KIND",
                  "DIM_MOVIE_TITLE", "DIM_SCREEN_TYPE", "DIM_COUNTRY"}
    text = "\n".join(agent._render_examples("Movies", movies_ids))
    assert "DIM_TITLE_KIND" in text and "METRIC_AVG_CLOSE_PRICE" not in text
    assert "structure only" not in text.lower()
    # A domain with no qualifying examples falls back, flagged.
    assert "STRUCTURE only" in "\n".join(agent._render_examples("Movies", {"DIM_X"}))


def test_contradictory_single_value_filters_become_grouping(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], [], [("DIM_TITLE_KIND", "show"), ("DIM_TITLE_KIND", "movie")])
    i = agent._contradictory_filters_to_grouping(i, movies_onto)
    assert i.filters == [] and i.dimensions == ["DIM_TITLE_KIND"]


def test_multi_value_filters_are_not_contradictory(movies_onto):
    i = _intent(movies_onto, [], ["DIM_GENRE"], [("DIM_GENRE", "Crime"), ("DIM_GENRE", "Thriller")])
    assert len(agent._contradictory_filters_to_grouping(i, movies_onto).filters) == 2


def test_requested_breakdown_added(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], [], [("DIM_GENRE", "Science-Fiction")])
    i = agent._add_requested_breakdown(i, "Average box office by market cap for Sci-Fi",
                                       movies_onto, ["DIM_MARKET_CAP", "DIM_GENRE", "DIM_TITLE_KIND"])
    assert i.dimensions == ["DIM_MARKET_CAP"]


# --- synthesis input stays within the context window ------------------------

class _CaptureLLM:
    def __init__(self, reply="Here are the results."):
        self.reply, self.messages = reply, None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self.reply)


def _wide_rows(n_rows, n_cols, cell_chars):
    return [{f"T.col{c}": f"row {r} " + "x" * cell_chars for c in range(n_cols)} for r in range(n_rows)]


def _synthesis_tokens(messages):
    return sum(agent._estimate_tokens(m.content) for m in messages)


def test_wide_result_fits_synthesis_budget(monkeypatch):
    llm = _CaptureLLM()
    monkeypatch.setattr(agent, "_base_llm", lambda **kw: llm)
    rows = _wide_rows(500, 12, 5000)  # long free-text cells, far over num_ctx
    agent.synthesize_answer("list them", {"status": "SUCCESS", "data": rows, "row_count": 500})
    system, user = llm.messages
    assert system.content == agent._SYNTHESIS_SYSTEM_PROMPT  # the rules are never what gets cut
    assert _synthesis_tokens(llm.messages) <= agent.SYNTHESIS_TOKEN_BUDGET
    data = json.loads(user.content.split("DATA:\n", 1)[1])
    assert data["row_count"] == 500 and data["truncated"] is True
    assert 1 <= data["rows_shown"] == len(data["rows"]) <= agent.MAX_ROWS_FOR_SYNTHESIS
    assert all(len(v) <= agent.CELL_MAX_CHARS for row in data["rows"] for v in row)


def test_small_result_is_sent_whole_as_a_table(monkeypatch):
    llm = _CaptureLLM()
    monkeypatch.setattr(agent, "_base_llm", lambda **kw: llm)
    rows = [{"T.symbol": "AAA", "T.price": 1.5}, {"T.symbol": "BBB", "T.price": 2}]
    agent.synthesize_answer("prices?", {"status": "SUCCESS", "data": rows})
    data = json.loads(llm.messages[1].content.split("DATA:\n", 1)[1])
    assert data == {"row_count": 2, "rows_shown": 2, "truncated": False,
                    "columns": ["T.symbol", "T.price"], "rows": [["AAA", 1.5], ["BBB", 2]]}


def test_tight_budget_drops_descriptions_and_clips_cells(monkeypatch):
    monkeypatch.setattr(agent, "SYNTHESIS_TOKEN_BUDGET",
                        agent._estimate_tokens(agent._SYNTHESIS_SYSTEM_PROMPT) + 150)
    fields = [{"column": "T.col0", "name": "zero", "description": "d" * 200}]
    content, sample = agent._fit_synthesis_input("q", fields, _wide_rows(40, 1, 400), 40)
    assert len(sample) == 1 and '"description"' not in content
    assert agent._estimate_tokens(content) <= 150


def test_metric_prompt_line_omits_cube_measure():
    onto = server.get_ontology()
    prompt, metric_ids, _ = agent._plan_prompt("average close price", onto)
    assert metric_ids and "cube measure" not in prompt


# --- domain inference ignores function words --------------------------------

def test_stopword_in_one_domain_does_not_tie_the_real_match(use_ontology):
    raw = fixtures.small_ontology()
    raw["dimensions"]["DIM_EXCHANGE"] = fixtures._dim(
        "exchange", "Equities", ["NSE", "NYSE"], description="Exchange the stock is listed in.")
    raw["dimensions"]["DIM_GENRE"]["synonyms"] = ["movies genre"]
    onto = use_ontology(raw)
    assert "in" not in onto["domain_vocab"]["Equities"]
    assert agent._infer_domain("List horror movies in theaters in India", onto) == "Movies"


def test_term_tokens_drop_stopwords():
    meta = fixtures._dim("screen type", "Movies", ["in_theaters"],
                         description="Where the title is shown: in theaters or on streaming.")
    toks = server._term_tokens("DIM_SCREEN_TYPE", meta)
    assert {"screen", "theaters", "streaming"} <= toks
    assert not toks & {"in", "the", "or", "on", "is"}


# --- question-scoped rules and examples --------------------------------------

def test_numeric_rule_only_for_comparisons():
    onto = server.get_ontology()
    plain, _, _ = agent._plan_prompt("average beta by market cap", onto, "Equities")
    numeric, _, _ = agent._plan_prompt("list tickers with beta above 1.5", onto, "Equities")
    assert "Numeric conditions" not in plain
    assert "Numeric conditions" in numeric


def test_examples_capped_and_closest_to_question():
    movies_ids = {"METRIC_ACTIVE_MOVIES", "METRIC_AVG_IMDB_RATING", "DIM_GENRE", "DIM_TITLE_KIND",
                  "DIM_MOVIE_TITLE", "DIM_SCREEN_TYPE", "DIM_COUNTRY"}
    examples, flagged = agent._select_examples("Movies", movies_ids, "list movies rated above 7")
    assert not flagged and len(examples) == agent.MAX_EXAMPLES
    assert "List movies with IMDb rating above 8" in [q for q, _, _ in examples]


def test_prompt_cache_keys_on_question_dependent_parts():
    onto = server.get_ontology()
    a, _, _ = agent._plan_prompt("average beta by market cap", onto, "Equities")
    b, _, _ = agent._plan_prompt("average beta above 1 by market cap", onto, "Equities")
    assert a != b  # same candidates, different rules: must not share a cached prompt


@pytest.fixture
def counted_onto(use_ontology):
    raw = fixtures.small_ontology()
    tickers = fixtures._metric("active tickers", "Equities", column="symbol")
    tickers["formula"] = "COUNT(DISTINCT stock_features.symbol)"
    raw["metrics"]["METRIC_ACTIVE_TICKERS"] = tickers
    return use_ontology(raw)


def test_how_many_gets_the_count_metric(counted_onto):
    equities = [m for m, meta in counted_onto["metrics"].items() if meta["domain"] == "Equities"]
    i = _intent(counted_onto, [], ["DIM_TICKER_SYMBOL"], [("DIM_MARKET_CAP", "4.LARGECAP")])
    i = agent._add_count_metric(i, "How many tickers are large cap?", counted_onto, equities)
    assert i.metrics == ["METRIC_ACTIVE_TICKERS"] and i.dimensions == []


def test_how_many_by_keeps_breakdown_and_chosen_metric_wins(counted_onto):
    equities = [m for m, meta in counted_onto["metrics"].items() if meta["domain"] == "Equities"]
    i = _intent(counted_onto, [], ["DIM_MARKET_CAP"], [])
    i = agent._add_count_metric(i, "How many tickers per market cap?", counted_onto, equities)
    assert i.metrics == ["METRIC_ACTIVE_TICKERS"] and i.dimensions == ["DIM_MARKET_CAP"]
    j = _intent(counted_onto, ["METRIC_AVG_BETA"], [], [])
    assert agent._add_count_metric(j, "How many ... beta", counted_onto, equities).metrics == ["METRIC_AVG_BETA"]
    k = _intent(counted_onto, [], ["DIM_TICKER_SYMBOL"], [])
    assert agent._add_count_metric(k, "List tickers", counted_onto, equities).metrics == []


# --- multi-value dimensions (genres) are filter-only ------------------------

def test_multi_value_dimension_is_filter_only_in_schema(movies_onto):
    dims = tuple(sorted(movies_onto["dimensions"]))
    model = agent._intent_model((), dims, agent._filter_only_ids(movies_onto, dims))
    model(filters=[{"dimension": "DIM_GENRE", "value": "Crime"}])
    with pytest.raises(Exception):
        model(dimensions=["DIM_GENRE"])


def test_multi_value_dimension_marked_filter_only_in_prompt(movies_onto):
    prompt, _, _ = agent._plan_prompt("box office by genre", movies_onto, "Movies")
    line = next(l for l in prompt.splitlines() if l.strip().startswith("DIM_GENRE"))
    assert "filter only" in line


def test_breakdown_never_adds_multi_value_dimension(movies_onto):
    i = _intent(movies_onto, ["METRIC_BOX_OFFICE_NET"], [], [])
    i = agent._add_requested_breakdown(i, "box office by genre", movies_onto, ["DIM_GENRE"])
    assert i.dimensions == []


def test_server_rejects_grouping_by_multi_value_dimension(movies_onto):
    out = server.compile_and_execute_intent(json.dumps(
        {"metrics": ["METRIC_BOX_OFFICE_NET"], "dimensions": ["DIM_GENRE"], "filters": []}))
    assert "can filter results but not group them" in out


def test_multi_value_filter_matches_whole_element(movies_onto, monkeypatch):
    sent = {}

    def fake_get(url, params, headers, timeout):
        sent.update(json.loads(params["query"]))
        return SimpleNamespace(status_code=200, json=lambda: {"data": []})

    monkeypatch.setattr(server.requests, "get", fake_get)
    server.compile_and_execute_intent(json.dumps(
        {"metrics": ["METRIC_BOX_OFFICE_NET"], "dimensions": [],
         "filters": [{"dimension": "DIM_GENRE", "value": "Crime"}]}))
    assert sent["filters"] == [{"member": "MovietekCatalog.genres", "operator": "contains",
                                "values": ['"Crime"']}]


# --- region: a default country filter ---------------------------------------

@pytest.fixture
def region_onto(use_ontology):
    raw = fixtures.small_ontology()
    raw["dimensions"]["DIM_COUNTRY"] = fixtures._dim("country", "Movies", ["IN", "US"],
                                                     table="tamasha_title_local", column="country")
    raw["dimensions"]["DIM_COUNTRY"]["value_aliases"] = {"india": "IN", "usa": "US", "america": "US"}
    return use_ontology(raw)


def _filters(intent):
    return [(f.dimension, f.value) for f in intent.filters]


def test_region_added_when_question_names_no_country(region_onto):
    i = _intent(region_onto, ["METRIC_BOX_OFFICE_NET"], [], [("DIM_GENRE", "Crime")])
    i = agent._apply_region(i, "box office for crime movies in theaters", region_onto, ["DIM_GENRE", "DIM_COUNTRY"], "IN")
    assert ("DIM_COUNTRY", "IN") in _filters(i)


@pytest.mark.parametrize("question, dims, filters", [
    ("box office for crime in the US", [], []),            # code as written
    ("box office for crime in America", [], []),           # alias
    ("box office by country", ["DIM_COUNTRY"], []),        # breakdown
    ("box office", [], [("DIM_COUNTRY", "US")]),           # model already filtered
])
def test_region_skipped_when_question_settles_country(region_onto, question, dims, filters):
    i = _intent(region_onto, ["METRIC_BOX_OFFICE_NET"], dims, filters)
    i = agent._apply_region(i, question, region_onto, ["DIM_COUNTRY"], "IN")
    assert ("DIM_COUNTRY", "IN") not in _filters(i)


def test_region_skipped_without_country_dimension_or_for_all(region_onto):
    i = _intent(region_onto, ["METRIC_AVG_ALPHA"], [], [])
    assert agent._apply_region(i, "average alpha", region_onto, ["DIM_MARKET_CAP"], "IN").filters == []
    assert agent._apply_region(i, "box office", region_onto, ["DIM_COUNTRY"], "ALL").filters == []


def test_defaults_are_movies_and_india():
    assert agent.DEFAULT_DOMAIN == "Movies" and agent.DEFAULT_REGION == "IN"
