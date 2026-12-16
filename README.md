# OntoTek

## What this app is

OntoTek lets someone ask a business question in plain English — "list action
and thriller and love movies", "give stocks where alpha is below -10" — and
get back a real, correct answer, without writing SQL or knowing the schema.
An LLM never touches the database directly: it only picks from a fixed,
governed vocabulary of metric/dimension ids and their allowed values (the
*ontology*), synced live from [OpenMetadata](https://open-metadata.org)'s
catalog/glossary and from Postgres's own distinct column values — not a file
on disk anywhere in this repo (see "Where the vocabulary actually lives"
below). That constrained choice — the "intent" — is validated, then
compiled by [app/server.py](app/server.py) (a FastMCP server) into a
[Cube](https://cube.dev) query (Cube owns join resolution, aggregation, and
SQL generation) that Cube executes against Postgres, and the result is
turned back into a short natural-language answer. The payoff: the model
can't invent a column, misspell a category, or write an unsafe query,
because it is never free to say anything outside the governed vocabulary.

## Example: how a question maps onto the ontology

Two live runs of the agent tester, each showing the same pipeline — natural
language -> ontology-constrained intent JSON -> Cube query -> answer — but a
different kind of mapping, depending on the domain.

### Movies: a conceptual mapping

![Movies domain: "List Action and Thriller And Comedy and Love Movies" resolves to four DIM_GENRE filters](deisgn/image_domain1.png)

`DIM_GENRE`'s `allowed_values` are `SELECT DISTINCT genre` straight from
Postgres (see "Design note" below) — there is no `"Love"` value in the
database. The question's wording has to be resolved by meaning against the
closed allowed-values list the system prompt hands the model
(`app/ontotek_agent.py`'s `_build_system_prompt`), under a hard
schema constraint that only an allowed value can be emitted:

| Phrase in the question | Resolved filter |
|---|---|
| "Love Movies" | `DIM_GENRE = "Romance"` |
| "Action ... Movies" | `DIM_GENRE = "Action & Adventure"` |
| "Thriller" / "Comedy" | `DIM_GENRE = "Thriller"` / `"Comedy"` (one filter per value, never merged) |

### Equities: a literal + rule-based mapping

![Equities domain: "Give stocks that has alpha less than -10 and beta greater than 1 and rsi < 20" resolves to three METRIC filters](deisgn/image_domain2.png)

Here the metric ids (`METRIC_AVG_ALPHA`/`BETA`/`RSI`) are near-literal matches
for the words in the question — the actual translation work is comparison
*language* into an operator, the same whether the question uses words or
symbols:

| Phrase in the question | Resolved filter |
|---|---|
| "alpha less than -10" | `METRIC_AVG_ALPHA lt "-10"` |
| "beta greater than 1" | `METRIC_AVG_BETA gt "1"` |
| "rsi < 20" | `METRIC_AVG_RSI lt "20"` |
| "stocks" (listing question) | `dimensions: ["DIM_TICKER_SYMBOL"]` |

Both paths run through the same validation/repair loop before a filter ever
reaches Cube: an unresolvable category filter is rejected outright
(`compile_and_execute_intent`), and a metric filter's operator/value pair is
re-derived straight from the question text whenever the model's own output
and the question's comparison-phrase count match 1:1
(`_repair_metric_filters` in `app/ontotek_agent.py`) — a documented safety
net for a small local model's tendency to lose the numeric value once a
question stacks two or more metric filters.

**Why the two domains differ.** Movies needed a conceptual leap: nothing in
the schema says "love" relates to "Romance" — the model supplies that from
its own world knowledge, constrained to pick only from the closed,
DB-sourced allowed-values list rather than inventing a new category.
Equities needed almost no semantic leap at all (the metric names are
close to literal) but stacks three separate numeric comparisons in one
sentence, mixing worded ("less than", "greater than") and symbolic ("<")
forms — which is exactly the shape of question the deterministic
operator-repair net above exists to get right.

## Where the data lives

Two domains, two data sources, both cataloged in OpenMetadata and tagged
under the `OntoTekSemantics` glossary with an OpenMetadata Domain
(`Equities` / `Movies`):

- **Equities** — `v_stock_features`, in the `alpha` schema of the local
  `mltek` Postgres database. Read through the least-privilege
  `ontotek_reader` role (`POSTGRES_READ_ONLY_URI` in `.env`), scoped to
  `alpha` only — `mltek`'s other schemas are never touched.
- **Movies** — three normalized tables in the separate `tamashavibe`
  Postgres database (same local cluster, different physical database):
  - `tamasha_title_mstr`: one row per movie or show (title, kind, year);
  - `tamasha_title_global`: per-title attributes (genres, ratings,
    description, language, female lead);
  - `tamasha_title_local`: one row per title × country × screen type
    (box office, trend, age rating, theater/streaming status).

  Both `global` and `local` have foreign keys to `mstr`. Read through the
  least-privilege `tamashavibe_reader` role (`SELECT` on those three tables
  only; `TAMASHAVIBE_READ_ONLY_URI` in `.env`) and Cube's own `tamashavibe`
  datasource (`CUBEJS_DS_TAMASHAVIBE_*` in `docker-compose.yml`).

## Setup, in order

All of this section's scripts/templates/SQL are one-time (or occasional)
setup — nothing agent request processing touches — and live under
[deploy/](deploy/), separate from the runtime code
(`app/server.py`, `app/ontotek_agent.py`, `app/ontotek_ui.py`), the
OpenMetadata/Cube loader code under [loader/](loader/), and the running
stack's own data (`openmetadata/docker-volume/`). The vocabulary itself
has no local file at all — see "Where the vocabulary actually lives" below.

1. **Scoped reader roles** (one-time):
   ```bash
   READER_PW=$(openssl rand -hex 24)
   psql "postgresql://namburi@localhost:5432/mltek" -v reader_password="$READER_PW" -f deploy/db/ontotek_schema.sql
   ```
   Creates `ontotek_reader`; grant it `SELECT` on `alpha`, then put
   `$READER_PW` into `.env` as part of `POSTGRES_READ_ONLY_URI`.

   Create `tamashavibe_reader` in the separate `tamashavibe` database, with
   `SELECT` on `tamasha_title_mstr`, `tamasha_title_global` and
   `tamasha_title_local` only:
   ```sql
   CREATE ROLE tamashavibe_reader LOGIN PASSWORD '...';
   GRANT CONNECT ON DATABASE tamashavibe TO tamashavibe_reader;
   GRANT USAGE ON SCHEMA public TO tamashavibe_reader;
   GRANT SELECT ON public.tamasha_title_mstr, public.tamasha_title_global,
                   public.tamasha_title_local TO tamashavibe_reader;
   ```
   Put its password into `.env` as `TAMASHAVIBE_READER_PASSWORD` plus
   `TAMASHAVIBE_READ_ONLY_URI` (see `.env.example`).

2. **Bring up the stack** — one [docker-compose.yml](docker-compose.yml) at
   the project root for everything: OpenMetadata (a dedicated Postgres
   container for its own metadata store, Elasticsearch, the OM server, an
   Airflow-based ingestion container; ~4-6GB RAM, a few minutes to start)
   *and* Cube (the query compiler). It auto-loads `.env` from this same
   directory, so `ONTOTEK_READER_PASSWORD`, `TAMASHAVIBE_READER_PASSWORD`, and
   `CUBEJS_API_SECRET` all need to be set there first (see `.env.example`).

   OpenMetadata's own backend Postgres (`openmetadata_postgresql`
   container, image `docker.getcollate.io/openmetadata/postgresql:2.0.2`)
   is a **separate Postgres server**, unrelated to the native `mltek`/
   `tamashavibe` Postgres instances the rest of this project targets — it holds
   `openmetadata_db` and `airflow_db`, exists only inside the Docker network
   (no host port published, avoiding a `:5432` collision with the native
   Postgres), and is disposable: rebuilding it from scratch just means
   re-running steps 3-5 below.
   ```bash
   docker compose up --detach
   curl -sf http://localhost:8585/api/v1/system/version   # OpenMetadata readiness
   curl -sf http://localhost:4000/cubejs-api/v1/meta       # Cube readiness + schema-load check
   ```
   OpenMetadata UI at `http://localhost:8585` (default
   `admin@open-metadata.org` / `admin`), version pinned in
   [loader/openmetadata/VERSION.md](loader/openmetadata/VERSION.md). Cube runs with
   `CUBEJS_DEV_MODE=true` (auth disabled) — see
   [loader/cube/VERSION.md](loader/cube/VERSION.md) before exposing it beyond localhost.
   All cubes (`VStockFeatures`, `TamashaTitleMstr`, `TamashaTitleGlobal`,
   `TamashaTitleLocal`) are **dynamically generated
   at Cube's own startup**, live from OpenMetadata — see
   [loader/cube/model/globals.py](loader/cube/model/globals.py) for how and
   why. `sql_table`, dimensions, and straightforward FK joins are
   auto-derived from column metadata; anything not derivable that way is
   hand-curated in
   [loader/cube/model/cube_overlays.json](loader/cube/model/cube_overlays.json).
   Examples are `TamashaTitleGlobal.genres` (a JSON array cast to text so it
   can be filtered) and the reverse `mstr` → `global`/`local` joins (so any
   of the three tables can be a query's root).

   Get the ingestion-bot's JWT (used by all the tooling below) and put it in
   `.env` as `OPENMETADATA_JWT_TOKEN`:
   ```bash
   ADMIN_TOKEN=$(curl -s -X POST http://localhost:8585/api/v1/users/login \
     -H "Content-Type: application/json" \
     -d '{"email":"admin@open-metadata.org","password":"YWRtaW4="}' \
     | python3 -c "import json,sys;print(json.load(sys.stdin)['accessToken'])")
   USER_ID=$(curl -s "http://localhost:8585/api/v1/users/name/ingestion-bot" \
     -H "Authorization: Bearer $ADMIN_TOKEN" | python3 -c "import json,sys;print(json.load(sys.stdin)['id'])")
   curl -s "http://localhost:8585/api/v1/users/auth-mechanism/$USER_ID" \
     -H "Authorization: Bearer $ADMIN_TOKEN" | python3 -c "import json,sys;print(json.load(sys.stdin)['config']['JWTToken'])"
   ```

3. **Ingest `alpha` and `tamashavibe`** into OpenMetadata. Runs inside the
   `ingestion` container (it already ships the `metadata` CLI + Postgres
   connector — no separate venv needed):
   ```bash
   set -a; source .env; set +a
   ./loader/openmetadata/render_alpha_ingestion_yaml.sh
   docker compose cp loader/openmetadata/alpha_ingestion.rendered.yaml ingestion:/tmp/alpha_ingestion.yaml
   docker compose exec ingestion metadata ingest -c /tmp/alpha_ingestion.yaml

   ./loader/openmetadata/render_tamashavibe_ingestion_yaml.sh
   docker compose cp loader/openmetadata/tamashavibe_ingestion.rendered.yaml ingestion:/tmp/tamashavibe_ingestion.yaml
   docker compose exec ingestion metadata ingest -c /tmp/tamashavibe_ingestion.yaml
   ```
   Both are required, not optional — `server.py`'s live ontology build
   reads both catalogs on every startup. Verify in the UI: Explore →
   Databases shows `mltek_alpha` → `mltek` → `alpha` → `v_stock_features`,
   and `tamashavibe` → `tamashavibe` → `public` → `tamasha_title_mstr` /
   `_global` / `_local`. Assign the three `tamasha_title_*` tables to the
   `Movies` Domain; `server.py` takes each term's domain from its table.

4. **Tag the vocabulary** — there's no seed file to run; each DIM_*/METRIC_*
   is a glossary term + a tag on its column (+ an `ontotekAggregation`
   custom property for metrics), authored directly in OpenMetadata. Use the
   CLI helper rather than clicking through the UI:
   ```bash
   source .venv-tools/bin/activate   # python3 -m venv .venv-tools && pip install -r loader/requirements.txt
   python loader/openmetadata/tag_vocabulary.py \
       --table v_stock_features --column wave \
       --term DIM_WAVE --name "wave pattern" --synonyms wave,elliott-wave
   ```
   `server.py`'s next startup reads it live — see "Where the vocabulary
   actually lives" below for the full mechanism.

5. **Run the server** (Cube is already up from step 2):
   ```bash
   pip install -r requirements.txt
   python app/server.py
   ```
   Every startup fetches fresh: the vocabulary's tagged tables from
   OpenMetadata, glossary terms, and `allowed_values` from Postgres — see
   `loader/ontology_loader.py`'s module docstring for exactly what's fetched
   and why it stays cheap even at catalog sizes far bigger than this
   demo's.

## Launching the UIs

Three UIs, once the stack is up (step 2) and the server's running (step 5):

| UI | URL | Login | What it's for |
|---|---|---|---|
| OpenMetadata | http://localhost:8585 | `admin@open-metadata.org` / `admin` | Browse the catalog (Explore → Databases), the `OntoTekSemantics` glossary, lineage. `loader/ontology_loader.py` reads this live on every `server.py` startup. |
| Cube Playground | http://localhost:4000 | none (dev mode, auth disabled) | Build/run queries against `VStockFeatures` and the `TamashaTitle*` cubes directly — measures, dimensions, generated SQL, and the security-context/data-source picker. Useful for checking a cube in isolation, outside the agent's fixed vocabulary. |
| OntoTek agent tester | http://localhost:8765 | none (local only) | `python3 app/ontotek_ui.py` — ask a question in plain English and see the local LLM's generated intent JSON plus the Cube result, or switch to "Manual / advanced mode" to hand-build an intent JSON directly against `compile_and_execute_intent` (e.g. to test the enum-rejection path with an invalid filter value). Needs Ollama running locally with `qwen2.5-coder:3b` pulled (`ollama pull qwen2.5-coder:3b`). |

```bash
# after `docker compose up --detach` (step 2) and installing requirements.txt:
python3 app/ontotek_ui.py
# -> OntoTek test UI running at http://localhost:8765
```

The MCP server itself (`app/server.py`, step 5) has no UI of its own — it's
stdio-based, meant to be driven by an MCP client (Claude Desktop/Code) or,
for manual testing, by `app/ontotek_ui.py` above.

## Where the vocabulary actually lives

There is **no local vocabulary file at all**. A column becomes part of
the vocabulary by being tagged, directly in OpenMetadata, with a glossary
term under the `OntoTekSemantics` glossary — `DIM_*` for a category
dimension, `METRIC_*` for a metric (which also needs an `ontotekAggregation`
custom property on that same column, set to `avg` or `countDistinct`). Use
`loader/openmetadata/tag_vocabulary.py` to do this (step 4 above) rather than
clicking through the UI.

At every `server.py` startup, `loader/ontology_loader.py` runs one bounded
OpenMetadata search query (`tags.tagFQN:OntoTekSemantics.*`) that returns
every tagged table+column in a single call — cost is O(number of tagged
columns), never O(total tables in the catalog). `loader/cube/model/globals.py`
does the equivalent on Cube's side, auto-generating each metric's Cube
measure from the same tags + custom property. Both derive a metric's exact
Cube measure name the same mechanical way (aggregation + PascalCase(column),
e.g. `avgRsi`, `countDistinctSymbol`) — they have to agree, since
`server.py` sends the name `ontology_loader.py` computed straight into a
Cube query.

What's still hand-authored, necessarily — the actual *decision* of which
columns belong in the vocabulary, their display name/synonyms, and (for
metrics) which aggregation makes sense — lives as data *in OpenMetadata
itself* (glossary terms + tags + the custom property), not as a file in
this repo. `loader/cube/model/cube_overlays.json` holds what's genuinely
not derivable from a (column, aggregation) pair — non-FK joins, excluded
columns, and a multi-column or conditional metric formula that doesn't fit
that shape.

### Value aliases and default filters

A synonym written as `alias=Allowed Value` on a `DIM_*` glossary term is a
**value alias**, not a synonym for the term. It maps a user's word onto one
of that dimension's allowed values. Examples on the Movies domain:

```bash
python loader/openmetadata/tag_vocabulary.py --schema-fqn tamashavibe.tamashavibe.public \
    --table tamasha_title_global --column genres --term DIM_GENRE --name genre \
    --synonyms "genre,category,sci-fi=Science-Fiction,love=Romance"
```

Value aliases are used in three places:

- **The server's value check.** "Sci-Fi" is accepted as `Science-Fiction`.
  A small typo tolerance in the agent also maps "Scific" there.
- **The prompt's value hints.** Only the alias's target is shown, without
  look-alikes such as "Sci-Fi & Fantasy".
- **Default filters.** If a question names exactly one value of a dimension
  through its aliases, and the model added no filter on that dimension, the
  filter is added. For example, `movies=movie` on `DIM_TITLE_KIND` turns
  "Sci-Fi movies" into `kind = movie`. Naming two values ("shows vs
  movies") adds nothing.

An alias whose target isn't a real value of the column is ignored.

## Access policy

OpenMetadata owns what terms mean. [policy/policy.yaml](policy/policy.yaml),
changed by pull request, owns what may be queried: domains, tables, blocked
columns, filter operators, the row limit, and the default domain and region.

- A term tagged in OpenMetadata works only if policy also allows its domain,
  table and column. Otherwise it is hidden from the model and the UI, refused
  by the server, and logged with the reason.
- An unknown or refused metric or dimension fails the request. It is never
  silently dropped.
- A result longer than `limits.max_rows` is cut and marked
  `row_limit_reached`.
- The default region is added as a filter on `region_dimension`, unless the
  question names a country or asks "by country".
- The file is read at startup, so restart the app after changing it (in
  Docker, rebuild the image). A missing or invalid file stops startup.

The policy covers queries made through `app/server.py`. It does not cover
anyone querying Cube directly on port 4000.

## Refreshing the vocabulary and scaling it

The ontology is a snapshot that can be swapped while the app runs, not
something fixed at import time. Changes you make in OpenMetadata (new tags,
glossary names, synonyms, descriptions) take effect without a restart in
any of these ways:

- automatically, once the snapshot is older than `ONTOLOGY_TTL_SECONDS`
  (default 300; `0` turns this off);
- through the **Reload Ontology** button in the test UI
  (`POST /api/ontology/refresh`);
- through the `reload_ontology` MCP tool.

If a reload fails, the last good snapshot keeps serving.

Each question sees only a scored slice of the vocabulary. The terms are
scored by how well their ids, names, synonyms and descriptions overlap the
question, and by any category values the question names. That same slice
builds both the system prompt and the JSON-schema `Literal` enums that
Ollama compiles into a grammar. As a result, neither one grows with the size
of the catalog. The prompt also includes each term's business name, synonyms
and description. The answer writer receives the business names of the
result's columns.

| Env var | Default | Effect |
|---|---|---|
| `ONTOTEK_MAX_CANDIDATES` | 30 | Most metrics (and, separately, dimensions) a question can see. A domain at or under this size is passed through whole. |
| `ONTOTEK_PROMPT_VALUES_CAP` | 20 | A dimension with more values than this lists only the values matching the question. |
| `ONTOTEK_PROMPT_TOKEN_BUDGET` | 5000 | Token limit for the system prompt, estimated at 3 characters per token (conservative for IDs and JSON). Above it, the lowest-scored candidates are dropped from both the prompt and the schema. |
| `ONTOTEK_MAX_EXAMPLES` | 2 | Worked examples per intent prompt: the ones closest to the question. Rules for numeric comparisons and free-text fields are added only when the question or its terms need them. |
| `ONTOTEK_SYNTHESIS_TOKEN_BUDGET` | `OLLAMA_NUM_CTX` − 1200 | Token limit for the answer writer's whole input. Above it, rows (at most 20, cells clipped to 200 chars) are halved, then field descriptions dropped, then cells clipped further, so Ollama never truncates the system prompt. |
| `ONTOTEK_MAX_ALLOWED_VALUES` | 10000 | Distinct values cached per dimension. For a column with more, a value outside the cache is checked with a parameterized query against the column before it is rejected. |
| `OLLAMA_NUM_CTX` | 8192 | Context window shared by the intent and synthesis calls. |
| `ONTOTEK_POLICY_PATH` | `policy/policy.yaml` | Policy file to load (see "Access policy"). |

Offline tests (no services needed): `pytest tests`.

## Design note: why `allowed_values` bypasses OpenMetadata's profiler

`loader/ontology_loader.py` queries Postgres directly (`SELECT DISTINCT ...`) for
dimension enum values instead of using OpenMetadata's data-profiler API. This
is deliberate: the profiler API's current shape wasn't verified against this
OpenMetadata release, while querying the already-trusted `ontotek_reader`/
`tamashavibe_reader` read-only connections is simpler and just as correct at this
demo's scale.
