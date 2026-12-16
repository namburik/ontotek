"""Loads and validates policy/policy.yaml: what the agent may query.

Policy is owned in GitHub; the ontology (what terms mean) is owned in
OpenMetadata. A term is usable only if both agree: it is tagged in
OpenMetadata, and its domain, table and column are permitted here.

Validation is strict (unknown keys, wrong types and unsupported values all
raise PolicyError), so a typo stops startup instead of weakening a rule.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "policy" / "policy.yaml"

# The most the query compiler (server.py) can do; policy can only narrow it.
SUPPORTED_OPERATORS = {
    "category": {"equals"},
    "metric": {"equals", "ne", "lt", "lte", "gt", "gte"},
    "free_text": set(),
}
SUPPORTED_GROUP_BY = {"multi_value": {"deny"}, "free_text": {"allow", "deny"}}
# Cube refuses a limit above 50000, and server.py asks for one row extra.
MAX_ROWS_CEILING = 49999


class PolicyError(ValueError):
    """The policy file is missing or invalid."""


@dataclass(frozen=True)
class Policy:
    domains: frozenset
    sources: dict  # "service.database.schema" -> frozenset of table names
    blocked_columns: frozenset
    filters: dict  # field kind -> tuple of operators
    group_by: dict  # field kind -> "allow" | "deny"
    max_rows: int
    default_domain: str
    default_region: str
    region_dimension: str

    def denial_reason(self, meta):
        """Why an ontology term may not be used, or None if it may."""
        domain, source, table = meta.get("domain"), meta.get("source"), meta.get("table")
        if domain not in self.domains:
            return f"domain {domain!r} is not allowed"
        if table not in self.sources.get(source, ()):
            return f"table '{source}.{table}' is not allowed"
        if f"{source}.{table}.{meta.get('column')}" in self.blocked_columns:
            return f"column '{table}.{meta.get('column')}' is blocked"
        return None

    def apply(self, raw):
        """(ontology with only permitted terms, {term_id: denial reason}).
        Relations pointing at a denied term are dropped too, so its name
        doesn't reach the prompt."""
        denied = {
            term_id: reason
            for section in ("metrics", "dimensions")
            for term_id, meta in raw.get(section, {}).items()
            if (reason := self.denial_reason(meta))
        }
        if not denied:
            return raw, denied

        def visible(target):
            return (target["id"] if isinstance(target, dict) else target) not in denied

        permitted = dict(raw)
        for section in ("metrics", "dimensions"):
            permitted[section] = {}
            for term_id, meta in raw.get(section, {}).items():
                if term_id in denied:
                    continue
                relations = {
                    kind: kept for kind, targets in meta.get("relations", {}).items()
                    if (kept := [t for t in targets if visible(t)])
                }
                permitted[section][term_id] = {**meta, "relations": relations}
        return permitted, denied


def _mapping(value, where, keys=None):
    if not isinstance(value, dict):
        raise PolicyError(f"{where} must be a mapping")
    if keys is not None and set(value) != set(keys):
        missing, unknown = set(keys) - set(value), set(value) - set(keys)
        raise PolicyError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(map(str, unknown))}")
    return value


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{where} must be non-empty text (quote it if YAML reads it as something else)")
    return value


def _texts(value, where, allow_empty=False):
    if not isinstance(value, list) or not (value or allow_empty):
        raise PolicyError(f"{where} must be a {'' if allow_empty else 'non-empty '}list")
    return [_text(v, where) for v in value]


def parse_policy(data) -> Policy:
    _mapping(data, "policy", ("version", "default", "domains", "sources", "blocked_columns",
                              "filters", "group_by", "limits", "defaults"))
    if type(data["version"]) is not int or data["version"] != 1:
        raise PolicyError("version must be 1")
    if data["default"] != "deny":
        raise PolicyError("default must be 'deny'")

    domains = frozenset(_texts(data["domains"], "domains"))
    sources = {
        _text(schema, "sources"): frozenset(_texts(tables, f"sources.{schema}"))
        for schema, tables in _mapping(data["sources"], "sources").items()
    }

    blocked = frozenset(_texts(data["blocked_columns"], "blocked_columns", allow_empty=True))
    for column in blocked:
        schema, _, rest = column.rpartition(".")[0].rpartition(".")
        if rest not in sources.get(schema, ()):
            raise PolicyError(f"blocked_columns: '{column}' is not "
                              f"service.database.schema.table.column of a table in sources")

    filters = {}
    for kind, operators in _mapping(data["filters"], "filters", SUPPORTED_OPERATORS).items():
        filters[kind] = tuple(_texts(operators, f"filters.{kind}", allow_empty=True))
        if extra := set(filters[kind]) - SUPPORTED_OPERATORS[kind]:
            raise PolicyError(f"filters.{kind}: unsupported operators {sorted(extra)}")

    group_by = dict(_mapping(data["group_by"], "group_by", SUPPORTED_GROUP_BY))
    for kind, choice in group_by.items():
        if _text(choice, f"group_by.{kind}") not in SUPPORTED_GROUP_BY[kind]:
            raise PolicyError(f"group_by.{kind} must be one of {sorted(SUPPORTED_GROUP_BY[kind])}")

    max_rows = _mapping(data["limits"], "limits", ("max_rows",))["max_rows"]
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_ROWS_CEILING:
        raise PolicyError(f"limits.max_rows must be a whole number from 1 to {MAX_ROWS_CEILING}")

    defaults = _mapping(data["defaults"], "defaults", ("domain", "region", "region_dimension"))
    for key, value in defaults.items():
        _text(value, f"defaults.{key}")
    if defaults["domain"] != "auto" and defaults["domain"] not in domains:
        raise PolicyError(f"defaults.domain '{defaults['domain']}' is not in domains")

    return Policy(
        domains=domains, sources=sources, blocked_columns=blocked, filters=filters,
        group_by=group_by, max_rows=max_rows, default_domain=defaults["domain"],
        default_region=defaults["region"], region_dimension=defaults["region_dimension"],
    )


def load_policy(path=None) -> Policy:
    """Policy from `path`, else ONTOTEK_POLICY_PATH, else policy/policy.yaml."""
    path = Path(path or os.environ.get("ONTOTEK_POLICY_PATH") or DEFAULT_PATH)
    try:
        return parse_policy(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, PolicyError) as e:
        raise PolicyError(f"Invalid policy file {path}: {e}") from e
