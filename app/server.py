import hashlib
import logging
import os
import json
import re
import sys
import threading
import time
from collections import defaultdict
import requests
import jwt
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# app/server.py lives one directory below the project root, where .env and
# the loader/ package live — add it to sys.path so `from loader...` resolves
# regardless of how this file is invoked (direct `python app/server.py`,
# `python -m app.server`, or an MCP client launching it with some other cwd).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.access_policy import load_policy
from loader.ontology_loader import build_ontology, value_exists

load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# What may be queried (policy/policy.yaml). Raises, so the server doesn't start,
# if the file is missing or invalid.
POLICY = load_policy()

# Initialize the OntoTek AI Data Gateway
mcp = FastMCP("OntoTek")

# Our filter-operator vocabulary -> Cube's own operator names (Cube's REST
# filter operators already match 1:1 except "ne", which Cube calls
# "notEquals").
NUMERIC_FILTER_OPERATORS = {
    "equals": "equals",
    "ne": "notEquals",
    "lt": "lt",
    "lte": "lte",
    "gt": "gt",
    "gte": "gte",
}

# Several dimensions in this dataset use an "N.LABEL" convention (e.g.
# "4.LARGECAP", "4.SP") that a person — and a small local LLM reproducing it
# from a prompt — naturally drops (just "large cap", "SP"). Rather than lean
# entirely on prompt engineering (unreliable for a 3B model), a category
# filter value that doesn't match exactly falls back to a prefix-stripped,
# case-insensitive comparison; it's only rejected if that still doesn't
# resolve to exactly one allowed value.
_CATEGORY_PREFIX_RE = re.compile(r"^\d+(\.\d+)*\.\s*")


def _normalize_category_value(v):
    return _CATEGORY_PREFIX_RE.sub("", v).strip().casefold()


def _resolve_category_value(val, allowed_values, value_aliases=None):
    """Returns the canonical allowed value matching `val`, or None. Exact,
    then prefix/case-insensitive, then an OpenMetadata-authored value alias
    (e.g. "sci-fi" -> "Science-Fiction"; see ontology_loader._split_value_aliases)."""
    if val in allowed_values:
        return val
    normalized = _normalize_category_value(val)
    matches = [av for av in allowed_values if _normalize_category_value(av) == normalized]
    if len(matches) == 1:
        return matches[0]
    for alias, target in (value_aliases or {}).items():
        if _normalize_category_value(alias) == normalized:
            return target
    return None

CUBE_API_URL = os.environ.get("CUBE_API_URL", "http://localhost:4000/cubejs-api/v1")
CUBE_API_SECRET = os.environ.get("CUBEJS_API_SECRET")

log = logging.getLogger("ontotek")

ONTOLOGY_TTL_SECONDS = float(os.environ.get("ONTOLOGY_TTL_SECONDS", "300"))

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return set(_WORD_RE.findall(str(text).lower()))


# Function words that carry no meaning about a term or domain. Descriptions
# are full of them, so without this filter a question word like "in" can match
# one domain's vocabulary, tie the real match ("movies") and leave the
# question with no domain at all — every dimension of every domain in the prompt.
STOPWORDS = frozenset(
    "a an the and or but nor of in on at to for from by with without into onto "
    "over under about as is are was were be been being has have had do does did "
    "it its this that these those there their they them he she his her we our "
    "you your i me my which who whom what when where why how than then so if "
    "not no also only just such can will would should could may might".split()
)


def content_tokens(text):
    """tokenize() minus STOPWORDS."""
    return tokenize(text) - STOPWORDS


def _term_tokens(term_id, meta):
    """Words a question might use to name this term: id words (minus the
    DIM_/METRIC_ prefix), display name, synonyms, description, relation names.
    Stopwords are dropped (see STOPWORDS)."""
    words = set(term_id.lower().split("_")[1:])
    words |= tokenize(meta.get("name", ""))
    for syn in meta.get("synonyms", []):
        words |= tokenize(syn)
    for alias in meta.get("value_aliases", {}):
        words |= tokenize(alias)
    words |= tokenize(meta.get("description", ""))
    for rel_type, targets in meta.get("relations", {}).items():
        if rel_type == "broader_chain":
            continue
        for t in targets:
            words |= tokenize(t.get("name", ""))
    return words - STOPWORDS


def _build_snapshot(raw):
    """Immutable per-load snapshot: the raw ontology plus every derived index
    the agent needs, computed once here so a request only does lookups.
    Terms the policy doesn't permit are removed first, so they reach neither
    the prompt, the UI nor compile_and_execute_intent."""
    raw, denied = POLICY.apply(raw)
    for term_id, reason in sorted(denied.items()):
        log.warning("Policy: %s hidden, %s", term_id, reason)
    metrics = raw.get("metrics", {})
    dimensions = raw.get("dimensions", {})
    version = hashlib.sha256(
        json.dumps({"metrics": metrics, "dimensions": dimensions}, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]

    domain_vocab = defaultdict(set)
    term_tokens = {}
    member_to_term = {}
    for section in ("metrics", "dimensions"):
        for term_id, meta in raw.get(section, {}).items():
            toks = _term_tokens(term_id, meta)
            term_tokens[term_id] = frozenset(toks)
            if meta.get("domain"):
                domain_vocab[meta["domain"]] |= toks | content_tokens(meta["domain"])
            for key in ("cube_measure", "cube_dimension"):
                if meta.get(key):
                    member_to_term.setdefault(meta[key], term_id)

    # normalized value -> {dim_id: canonical value}, for spotting a category
    # value named in the question (e.g. "large cap" -> DIM_MARKET_CAP).
    value_index = defaultdict(dict)
    for dim_id, meta in dimensions.items():
        for v in meta.get("allowed_values", []):
            value_index[_normalize_category_value(str(v))][dim_id] = v
        for alias, v in meta.get("value_aliases", {}).items():
            value_index[_normalize_category_value(alias)].setdefault(dim_id, v)

    return {
        "version": version,
        "loaded_at": time.time(),
        "metrics": metrics,
        "dimensions": dimensions,
        "domain_vocab": {d: frozenset(w) for d, w in domain_vocab.items()},
        "term_tokens": term_tokens,
        "member_to_term": member_to_term,
        "value_index": dict(value_index),
    }


class OntologyStore:
    """Holds the current ontology snapshot and swaps it atomically on reload.

    Built live from OpenMetadata + Postgres (see loader/ontology_loader.py) —
    first at startup (fail fast on misconfiguration), then lazily whenever the
    snapshot is older than ONTOLOGY_TTL_SECONDS, or on demand via refresh().
    A failed reload logs and keeps the last good snapshot. All expensive work
    (fetch + index build) happens outside the lock; the lock only guards the
    pointer swap and the "one reload at a time" flag."""

    def __init__(self, loader=build_ontology, ttl=ONTOLOGY_TTL_SECONDS):
        self._loader = loader
        self._ttl = ttl
        self._lock = threading.Lock()
        self._reloading = False
        self._snapshot = _build_snapshot(self._loader())

    def get(self):
        snap = self._snapshot
        if self._ttl > 0 and time.time() - snap["loaded_at"] > self._ttl:
            self.refresh(raise_errors=False)
            snap = self._snapshot
        return snap

    def refresh(self, raise_errors=True):
        with self._lock:
            if self._reloading:
                return self._snapshot  # another thread is already reloading
            self._reloading = True
        try:
            new = _build_snapshot(self._loader())
            with self._lock:
                self._snapshot = new
            return new
        except Exception:
            log.exception("Ontology reload failed; keeping snapshot %s", self._snapshot["version"])
            if raise_errors:
                raise
            # Push loaded_at forward so a failing backend isn't hammered on every request.
            with self._lock:
                self._snapshot = {**self._snapshot, "loaded_at": time.time()}
            return self._snapshot
        finally:
            with self._lock:
                self._reloading = False


_STORE = OntologyStore()


def get_ontology():
    """Current snapshot: {"version", "loaded_at", "metrics", "dimensions", ...indexes}.
    Read it once per request and use that one reference throughout."""
    return _STORE.get()


def refresh_ontology():
    return _STORE.refresh()


def _cube_headers():
    # Cube's dev mode (CUBEJS_DEV_MODE=true) disables auth entirely, but a
    # signed token is sent whenever a secret is configured so this keeps
    # working if dev mode is ever turned off.
    if not CUBE_API_SECRET:
        return {}
    token = jwt.encode({"iat": int(time.time())}, CUBE_API_SECRET, algorithm="HS256")
    return {"Authorization": token}


@mcp.resource("schema://ontotek-graph")
def get_ontotek_ontology() -> str:
    """
    Returns the mandatory semantic context and constraints for building intents.
    The LLM must query this first to match user phrases to correct Semantic IDs.
    """
    onto = get_ontology()
    return json.dumps(
        {"version": onto["version"], "metrics": onto["metrics"], "dimensions": onto["dimensions"]},
        indent=2,
    )


@mcp.tool()
def reload_ontology() -> str:
    """Re-reads the vocabulary from OpenMetadata + Postgres without a restart
    (new tags, glossary names/synonyms/descriptions, allowed values)."""
    onto = refresh_ontology()
    return json.dumps({
        "version": onto["version"],
        "metrics": len(onto["metrics"]),
        "dimensions": len(onto["dimensions"]),
    })


def _resolve_or_lookup(val, meta):
    """In-memory allowlist first; for a dimension whose distinct values
    exceeded the cached cap, a parameterized existence check against the
    source column before rejecting."""
    resolved = _resolve_category_value(val, meta["allowed_values"], meta.get("value_aliases"))
    if resolved is None and meta.get("values_truncated"):
        try:
            if value_exists(meta["service"], meta["schema"], meta["table"], meta["column"],
                            val, is_array=meta.get("multi_value", False)):
                resolved = val
        except Exception:
            log.exception("value_exists lookup failed for %s", meta.get("column"))
    return resolved


@mcp.tool()
def compile_and_execute_intent(intent_json: str) -> str:
    """
    Compiles an abstract semantic intent JSON block into a Cube query and runs
    it against Cube's semantic layer (https://cube.dev), which owns join
    resolution, aggregation, and SQL generation against Postgres.
    Input MUST be a strict JSON string mapping exclusively to verified OntoTek metric/dimension IDs.

    Example input:
    {
      "metrics": ["METRIC_AVG_CLOSE_PRICE"],
      "dimensions": ["DIM_MARKET_CAP"],
      "filters": [{"dimension": "DIM_MARKET_CAP", "value": "5.MEGACAP"}]
    }
    """
    try:
        onto = get_ontology()
        metrics_meta = onto["metrics"]
        dims_meta = onto["dimensions"]
        payload = json.loads(intent_json)

        cube_measures = []
        cube_dimensions = []
        cube_filters = []

        # 1. Resolve Metrics -> Cube measures
        # An id that is unknown, or hidden by policy, fails the whole request:
        # dropping it would answer a different question than the one asked.
        for metric_id in payload.get("metrics", []):
            if metric_id not in metrics_meta:
                return f"OntoTek Error: metric '{metric_id}' is unknown or not permitted."
            cube_measures.append(metrics_meta[metric_id]["cube_measure"])

        # 2. Resolve Dimensions -> Cube dimensions
        for dim_id in payload.get("dimensions", []):
            if dim_id not in dims_meta:
                return f"OntoTek Error: dimension '{dim_id}' is unknown or not permitted."
            meta = dims_meta[dim_id]
            if meta.get("multi_value") and POLICY.group_by["multi_value"] == "deny":
                # Cube groups by the whole serialized array, so each row
                # would be a value COMBINATION (e.g. ["Crime", "Drama"]).
                return (
                    f"OntoTek Error: '{dim_id}' holds several values per item — it can "
                    f"filter results but not group them."
                )
            if meta.get("display_only") and POLICY.group_by["free_text"] == "deny":
                return f"OntoTek Error: '{dim_id}' is free text — policy doesn't allow showing it."
            cube_dimensions.append(meta["cube_dimension"])

        # 3. Resolve Filters with Strict Enum Matching (Anti-Injection Protection)
        # kept as an app-level check ahead of Cube, which is itself immune to
        # injection (it parameterizes filter values), so this preserves the
        # tool's documented "unmapped value" contract rather than relying on
        # Cube's error message shape.
        #
        # Two filter shapes share the "dimension" field: a DIM_* id (category
        # — exact match against a live-fetched allowed_values list) or a
        # METRIC_* id (numeric threshold — e.g. alpha < -50 — filtered on the
        # metric's own raw column via its cube_dimension, not the aggregate
        # cube_measure used when the same id appears in payload["metrics"]).
        for filter_item in payload.get("filters", []):
            dim_id = filter_item["dimension"]
            val = filter_item["value"]
            operator = filter_item.get("operator", "equals")

            if dim_id in dims_meta:
                meta = dims_meta[dim_id]
                if meta.get("display_only"):
                    return (
                        f"OntoTek Error: '{dim_id}' is free text — it can be shown in "
                        f"results but not used as a filter."
                    )
                if operator not in POLICY.filters["category"]:
                    return (
                        f"OntoTek Error: '{dim_id}' is a category — filter operator '{operator}' "
                        f"is not allowed. Allowed: {list(POLICY.filters['category'])}."
                    )
                resolved_val = _resolve_or_lookup(val, meta)
                if resolved_val is None:
                    return f"OntoTek Error: Access denied for unmapped category filter value: '{val}'"
                # A multi_value dimension (e.g. a movie's genres) is really a
                # JSON array serialized to text in Cube (see
                # ontology_loader.py's fetch_distinct_array_values) — an
                # "equals" match would compare against the WHOLE array
                # string and never match a single element, so this uses
                # Cube's "contains" (ILIKE) instead. The user-facing contract
                # is unchanged: the model still only ever says "equals" above.
                # The value is matched with its JSON quotes ("Fantasy"), so it
                # can't also hit a longer element ("Sci-Fi & Fantasy").
                multi = meta.get("multi_value")
                cube_filters.append({
                    "member": meta["cube_dimension"],
                    "operator": "contains" if multi else "equals",
                    "values": [json.dumps(resolved_val, ensure_ascii=False) if multi else resolved_val],
                })

            elif dim_id in metrics_meta:
                meta = metrics_meta[dim_id]
                if operator not in POLICY.filters["metric"]:
                    return (
                        f"OntoTek Error: '{dim_id}' is numeric — unsupported filter "
                        f"operator '{operator}'. Use one of: {sorted(POLICY.filters['metric'])}."
                    )
                try:
                    float(val)
                except ValueError:
                    return f"OntoTek Error: '{dim_id}' is numeric — filter value '{val}' is not a number."
                cube_filters.append({
                    "member": meta["cube_dimension"],
                    "operator": NUMERIC_FILTER_OPERATORS[operator],
                    "values": [val],
                })

            else:
                return f"OntoTek Error: unknown filter field '{dim_id}'."

        if not cube_measures and not cube_dimensions:
            return "OntoTek Error: No valid metrics or dimensions selected."

        cube_query = {
            "measures": cube_measures,
            "dimensions": cube_dimensions,
            "filters": cube_filters,
            # One extra row, to tell "exactly max_rows" from "more than that".
            "limit": POLICY.max_rows + 1,
        }

        # 4. Execute against Cube (Cube owns the Postgres connection + read-only role)
        resp = requests.get(
            f"{CUBE_API_URL}/load",
            params={"query": json.dumps(cube_query)},
            headers=_cube_headers(),
            timeout=30,
        )
        body = resp.json()
        if resp.status_code != 200 or "error" in body:
            return json.dumps({
                "status": "COMPILATION_FAILED",
                "error": body.get("error", f"Cube returned HTTP {resp.status_code}"),
            }, indent=2)

        results = body.get("data", [])
        response = {"status": "SUCCESS", "cube_query": cube_query}
        if len(results) > POLICY.max_rows:
            results = results[:POLICY.max_rows]
            response["row_limit_reached"] = True
        response.update(row_count=len(results), data=results)
        return json.dumps(response, indent=2, default=str)

    except Exception as e:
        return json.dumps({
            "status": "COMPILATION_FAILED",
            "error": str(e)
        }, indent=2)


if __name__ == "__main__":
    mcp.run()
