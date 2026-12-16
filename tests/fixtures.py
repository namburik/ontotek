"""Synthetic ontologies shaped like loader.ontology_loader.build_ontology()'s output."""


def _metric(name, domain, table="stock_features", column=None, synonyms=(), description=""):
    column = column or name.replace(" ", "_")
    cube = "".join(p.capitalize() for p in table.split("_"))
    member = column.split("_")[0] + "".join(p.capitalize() for p in column.split("_")[1:])
    return {
        "name": name,
        "synonyms": list(synonyms),
        "description": description,
        "domain": domain,
        "formula": f"AVG({table}.{column})",
        "source": "mltek_alpha.mltek.alpha",
        "table": table,
        "column": column,
        "requires_aggregation": True,
        "cube_measure": f"{cube}.avg{member[0].upper()}{member[1:]}",
        "cube_dimension": f"{cube}.{member}",
        "relations": {},
    }


def _dim(name, domain, values, table="stock_features", column=None, synonyms=(), description="",
         display_only=False, values_truncated=False):
    column = column or name.replace(" ", "_")
    cube = "".join(p.capitalize() for p in table.split("_"))
    member = column.split("_")[0] + "".join(p.capitalize() for p in column.split("_")[1:])
    return {
        "name": name,
        "synonyms": list(synonyms),
        "description": description,
        "domain": domain,
        "multi_value": False,
        "display_only": display_only,
        "service": "mltek_alpha",
        "schema": "alpha",
        "source": "mltek_alpha.mltek.alpha",
        "table": table,
        "column": column,
        "allowed_values": list(values),
        "cardinality": len(values),
        "values_truncated": values_truncated,
        "cube_dimension": f"{cube}.{member}",
        "relations": {},
    }


def small_ontology():
    """Demo-sized: two domains, a handful of terms each (all fit under MAX_CANDIDATES)."""
    return {
        "metrics": {
            "METRIC_AVG_ALPHA": _metric("alpha", "Equities", column="alpha",
                                        description="Excess return versus the benchmark."),
            "METRIC_AVG_BETA": _metric("beta", "Equities", column="beta"),
            "METRIC_BOX_OFFICE_NET": _metric("box office", "Movies", table="movietek_catalog",
                                             column="box_office", synonyms=["takings"]),
        },
        "dimensions": {
            "DIM_MARKET_CAP": _dim("market cap", "Equities",
                                   ["3.MIDCAP", "4.LARGECAP", "5.MEGACAP"], column="marketcap"),
            "DIM_TICKER_SYMBOL": _dim("ticker symbol", "Equities", ["AAPL", "MSFT"], column="symbol"),
            "DIM_GENRE": _dim("genre", "Movies", ["Crime", "Sci-Fi", "Thriller"],
                              table="movietek_catalog", column="genres"),
        },
    }


def large_ontology(n_metrics=3000, n_dims=3000, big_dim_values=10000):
    """Enterprise-sized: thousands of terms in one domain, one high-cardinality dimension."""
    onto = small_ontology()
    for i in range(n_metrics):
        onto["metrics"][f"METRIC_KPI_{i:05d}"] = _metric(
            f"kpi {i:05d}", "Equities", column=f"kpi_{i:05d}",
            description=f"Synthetic KPI number {i} used for scale testing.",
        )
    for i in range(n_dims):
        onto["dimensions"][f"DIM_ATTR_{i:05d}"] = _dim(
            f"attr {i:05d}", "Equities", [f"v{i}_a", f"v{i}_b"], column=f"attr_{i:05d}",
        )
    onto["metrics"]["METRIC_ZETA_WIDGET"] = _metric(
        "zeta widget yield", "Equities", column="zeta",
        synonyms=["widget return"],
        description="Net yield on zeta widgets after fees; excludes hedging gains.",
    )
    onto["dimensions"]["DIM_CUSTOMER"] = _dim(
        "customer", "Equities", [f"Customer {i:06d}" for i in range(big_dim_values)],
        column="customer_name", values_truncated=True,
        description="Billing customer legal name.",
    )
    return onto
