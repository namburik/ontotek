"""Local test UI for the OntoTek NL agent (ontotek_agent.py -> server.py).

Lets you type a natural-language question, see the intent JSON the local LLM
(qwen2.5-coder:3b via Ollama) generated from it, and the Cube result it produced —
plus a manual/advanced mode for hand-crafting intents directly against
compile_and_execute_intent, bypassing the LLM.

Run: python3 test_ui.py
Then open http://localhost:8765
"""
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import server as ontotek_server
import ontotek_agent

PORT = 8765
UI_MAX_VALUES_PER_DIM = 200


# Example questions per OpenMetadata Domain, each with the term ids it relies
# on. ui_catalog shows one only while every id still exists in that domain,
# so an ontology change hides a stale example instead of offering a question
# that can no longer be answered.
EXAMPLE_QUESTIONS = {
    "Movies": [
        ("How many Sci-Fi movies are there?", ["METRIC_ACTIVE_MOVIES", "DIM_GENRE", "DIM_TITLE_KIND"]),
        ("List horror movies in theaters in India",
         ["DIM_MOVIE_TITLE", "DIM_GENRE", "DIM_TITLE_KIND", "DIM_SCREEN_TYPE", "DIM_COUNTRY"]),
        ("Count movies by genre and language",
         ["METRIC_ACTIVE_MOVIES", "DIM_GENRE", "DIM_ORIGINAL_LANGUAGE", "DIM_TITLE_KIND"]),
        ("Average IMDb rating by country for Crime & Thriller shows",
         ["METRIC_AVG_IMDB_RATING", "DIM_COUNTRY", "DIM_GENRE", "DIM_TITLE_KIND"]),
    ],
    "Equities": [
        ("Average close price by market cap", ["METRIC_AVG_CLOSE_PRICE", "DIM_MARKET_CAP"]),
        ("List symbols with Large Market Cap", ["DIM_TICKER_SYMBOL", "DIM_MARKET_CAP"]),
        ("List tickers where beta > 1.5 and alpha < -10",
         ["DIM_TICKER_SYMBOL", "METRIC_AVG_BETA", "METRIC_AVG_ALPHA"]),
    ],
}


def ui_catalog(onto):
    """What the page needs from an ontology snapshot: term names, domains,
    Cube members (to label result columns), capped value lists, and the
    example questions still valid for it. Sent with the page and again by
    /api/ontology/refresh, so a reload updates the page without a refresh."""
    terms = {}
    for kind, section, member_key in (("metric", "metrics", "cube_measure"),
                                      ("dimension", "dimensions", "cube_dimension")):
        for tid, meta in onto.get(section, {}).items():
            term = {"kind": kind, "name": meta.get("name") or tid,
                    "domain": meta.get("domain"), "member": meta.get(member_key)}
            if kind == "metric":
                term["column_member"] = meta.get("cube_dimension")
            else:
                # Capped: a high-cardinality column would otherwise inline
                # thousands of values into the page; others can still be typed.
                values = meta.get("allowed_values", [])
                term["values"] = [str(v) for v in values[:UI_MAX_VALUES_PER_DIM]]
                term["values_truncated"] = bool(meta.get("values_truncated")) or len(values) > UI_MAX_VALUES_PER_DIM
                term["display_only"] = bool(meta.get("display_only"))
            terms[tid] = term
    domains = sorted({t["domain"] for t in terms.values() if t["domain"]})
    examples = {
        d: [q for q, ids in EXAMPLE_QUESTIONS.get(d, ()) if all(terms.get(i, {}).get("domain") == d for i in ids)]
        for d in domains
    }
    loaded = time.localtime(onto["loaded_at"])
    return {
        "version": onto["version"],
        "loaded_label": time.strftime("%Y-%m-%d", loaded),
        "loaded_full": time.strftime("%Y-%m-%d %H:%M:%S", loaded),
        "domains": domains,
        "terms": terms,
        "examples": examples,
        "default_domain": ontotek_agent.DEFAULT_DOMAIN,
        "default_region": ontotek_agent.DEFAULT_REGION,
        "region_dimension": ontotek_agent.REGION_DIMENSION,
    }


def _catalog_json(onto):
    # "</" escaped so a value containing "</script>" can't end the script block.
    return json.dumps(ui_catalog(onto), ensure_ascii=False).replace("</", "<\\/")


def render_page():
    return PAGE_TEMPLATE.replace("__CATALOG_JSON__", _catalog_json(ontotek_server.get_ontology()))


# Plain string, not an f-string: the page is built client-side from CATALOG.
PAGE_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OntoTek Agent</title>
<style>
  :root { --accent: #2457c5; --accent-dark: #1d48a6; --border: #e1e4e8; --muted: #6a737d; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2328; background: #f7f8fa; }
  h1 { font-size: 1.35rem; margin: 0; }
  h4 { margin: 1rem 0 0.4rem; font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  code { background: #f1f3f5; padding: 1px 4px; border-radius: 3px; font-size: 0.85em; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }
  .badge { font-size: 0.65rem; font-weight: 700; letter-spacing: 0.06em; color: var(--accent); background: #e8effc; border-radius: 999px; padding: 3px 8px; vertical-align: middle; margin-left: 0.5rem; }
  .meta { color: var(--muted); font-size: 0.82rem; display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; }
  .meta a { color: var(--accent); text-decoration: none; }
  .meta a:hover { text-decoration: underline; }
  .intro { color: var(--muted); margin: 0.5rem 0 1.2rem; }
  .card { background: #fff; border: 1px solid var(--border); border-radius: 12px; box-shadow: 0 1px 3px rgba(16, 24, 40, 0.06); padding: 1rem 1.2rem; margin-bottom: 1rem; }
  button { font: inherit; font-size: 0.9rem; padding: 7px 14px; border-radius: 8px; border: 1px solid #c9ced4; background: #fff; color: #1f2328; cursor: pointer; }
  button:hover { background: #f3f4f6; }
  button:disabled { opacity: 0.6; cursor: default; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: var(--accent-dark); }
  button.small { padding: 3px 10px; font-size: 0.8rem; }
  button.link { border: none; background: none; color: #b42318; padding: 2px 6px; font-size: 0.8rem; }
  select, textarea { font: inherit; border: 1px solid #c9ced4; border-radius: 8px; background: #fff; color: inherit; }
  select { padding: 5px 8px; font-size: 0.9rem; }
  select:focus, textarea:focus, button:focus-visible { outline: 2px solid rgba(36, 87, 197, 0.35); outline-offset: 1px; }
  .ask-row { display: flex; gap: 0.5rem; align-items: flex-start; }
  #question { flex: 1; resize: none; padding: 9px 12px; font-size: 1rem; line-height: 1.4; min-height: 1.4em; overflow-y: hidden; }
  .options { margin-top: 0.7rem; color: #444; display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; font-size: 0.9rem; }
  .hint { color: var(--muted); font-size: 0.78rem; margin-left: auto; }
  .chip { font-size: 0.8rem; padding: 3px 11px; border-radius: 999px; border: 1px solid #d0d5db; background: #fff; }
  .chip:hover { background: #f0f4fd; border-color: var(--accent); }
  .muted { color: var(--muted); }
  .spinner { display: inline-block; width: 0.8em; height: 0.8em; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: spin 0.7s linear infinite; vertical-align: -0.1em; margin-right: 0.35em; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .sync { font-size: 0.78rem; font-weight: 600; border-radius: 999px; padding: 2px 9px; }
  .sync:empty { display: none; }
  .sync.ok { color: #1a7f37; background: #dafbe1; }
  .sync.bad { color: #b42318; background: #fde7e7; }
  .answer { background: #f2f8f3; border-left: 4px solid #2f8f46; padding: 0.8rem 1rem; border-radius: 6px; font-size: 1.05rem; line-height: 1.5; margin-bottom: 0.8rem; }
  .error { background: #fdf1f1; border-left: 4px solid #c33; padding: 0.8rem 1rem; border-radius: 6px; white-space: pre-wrap; font-size: 0.88rem; margin-bottom: 0.8rem; }
  .tabs { display: flex; gap: 0.2rem; border-bottom: 1px solid var(--border); margin-bottom: 0.7rem; }
  .tab { border: none; border-bottom: 2px solid transparent; border-radius: 0; background: none; padding: 6px 12px; color: var(--muted); }
  .tab:hover { background: none; color: #1f2328; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); font-weight: 600; }
  .toolbar { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; font-size: 0.85rem; }
  .toolbar .spacer { flex: 1; }
  .table-wrap { max-height: 420px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
  th { position: sticky; top: 0; background: #f6f8fa; text-align: left; font-weight: 600; padding: 6px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  td { padding: 5px 10px; border-bottom: 1px solid #f0f1f3; vertical-align: top; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .code { position: relative; }
  .code .copy { position: absolute; top: 8px; right: 8px; }
  .code pre { background: #f6f8fa; border: 1px solid var(--border); border-radius: 8px; padding: 0.9rem; margin: 0; overflow: auto; max-height: 420px; font-size: 0.82rem; }
  details > summary { cursor: pointer; font-weight: 600; color: #444; margin: 1.5rem 0 0.8rem; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  .term-list { max-height: 260px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; padding: 0.3rem 0.5rem; }
  .row { display: block; margin: 0.25rem 0; font-size: 0.88rem; }
  .row .dim { color: var(--muted); }
  .filter-row { display: flex; gap: 0.5rem; margin: 0.35rem 0; align-items: center; }
  #intent { width: 100%; box-sizing: border-box; height: 8rem; font-family: ui-monospace, Menlo, monospace; font-size: 0.85rem; padding: 8px; }
  .check { font-size: 0.85rem; margin: 0.3rem 0; }
  .check.ok { color: #1a7f37; }
  .check.warn { color: #9a6700; }
  .check.bad { color: #b42318; }
  #manual-result { margin-top: 1rem; }
</style>
</head>
<body>
<header>
  <h1>OntoTek Agent<span class="badge">BETA</span></h1>
  <div class="meta">
    <span>Last updated: <span id="onto-version"></span></span>
    <span id="sync-status" class="sync" role="status"></span>
    <button type="button" id="reload-btn" class="small" onclick="refreshOntology()">Reload Ontology</button>
    <a href="/schema" target="_blank" rel="noopener">View raw ontology ↗</a>
  </div>
</header>
<p class="intro">Ask natural-language questions across your synced semantic models.</p>

<div class="card">
  <div class="ask-row">
    <textarea id="question" rows="1" placeholder="e.g. How many Sci-Fi movies are there?" autofocus></textarea>
    <button id="ask-btn" class="primary" onclick="askAgent()">Ask Agent</button>
    <button type="button" onclick="clearQuestion()">Clear</button>
  </div>
  <div class="options">
    <label for="domain-select">Domain:</label>
    <select id="domain-select"></select>
    <label for="region-select">Region:</label>
    <select id="region-select"></select>
    <span class="hint">Enter or ⌘/Ctrl+Enter to ask · Shift+Enter for a new line</span>
  </div>
  <div class="options" id="examples">
    <span class="muted">Try:</span>
    <span id="example-chips" style="display:contents"></span>
  </div>
</div>

<div id="agent-result"></div>

<details id="manual">
<summary>Manual / advanced mode (build an intent by hand, bypassing the LLM)</summary>
<div class="card">
  <div class="options" style="margin-top:0">
    <label for="manual-domain">Domain:</label>
    <select id="manual-domain"></select>
  </div>
  <div class="grid2">
    <div><h4>Metrics</h4><div id="metric-list" class="term-list"></div></div>
    <div><h4>Dimensions</h4><div id="dim-list" class="term-list"></div></div>
  </div>
  <h4>Filters</h4>
  <div id="filters"></div>
  <button type="button" class="small" onclick="addFilter()">+ Add filter</button>
  <h4>Intent JSON <span style="text-transform:none; letter-spacing:0">(built from the form; edit freely, e.g. to test invalid values)</span></h4>
  <textarea id="intent" spellcheck="false"></textarea>
  <div id="intent-check"></div>
  <button class="primary" onclick="runIntent()">Run</button>
  <div id="manual-result"></div>
</div>
</details>

<script>
let CATALOG = __CATALOG_JSON__;
const $ = id => document.getElementById(id);

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s == null ? '' : String(s);
  return d.innerHTML.replace(/"/g, '&quot;');
}

// ---- catalog-driven parts of the page --------------------------------------

function renderSnapshot() {
  const el = $('onto-version');
  el.textContent = CATALOG.loaded_label;
  el.title = `Snapshot ${CATALOG.version}, loaded ${CATALOG.loaded_full}`;
}

function renderDomainSelect(sel, firstLabel, firstValue = '', preferred = '') {
  const current = sel.value || preferred;
  sel.innerHTML = `<option value="${esc(firstValue)}">${esc(firstLabel)}</option>` +
    CATALOG.domains.map(d => `<option value="${esc(d)}">${esc(d)}</option>`).join('');
  if (CATALOG.domains.includes(current)) sel.value = current;
}

const REGION_NAMES = {IN: 'India', US: 'United States'};

function renderRegionSelect() {
  const sel = $('region-select');
  const current = sel.value || CATALOG.default_region;
  const codes = (CATALOG.terms[CATALOG.region_dimension] || {}).values || [];
  sel.innerHTML = '<option value="ALL">All regions</option>' +
    codes.map(c => `<option value="${esc(c)}">${esc(REGION_NAMES[c] || c)}</option>`).join('');
  sel.value = codes.includes(current) ? current : 'ALL';
}

function renderExamples() {
  const d = $('domain-select').value;
  const qs = CATALOG.domains.includes(d) ? (CATALOG.examples[d] || [])
               : CATALOG.domains.flatMap(x => (CATALOG.examples[x] || []).slice(0, 2));
  $('examples').hidden = !qs.length;
  $('example-chips').innerHTML = qs.map(q => `<button type="button" class="chip">${esc(q)}</button>`).join('');
}

function renderAll() {
  renderSnapshot();
  renderDomainSelect($('domain-select'), 'Auto-detect', 'auto', CATALOG.default_domain);
  renderRegionSelect();
  renderDomainSelect($('manual-domain'), 'All domains');
  renderExamples();
  renderManual();
}

function memberNames() {
  const names = {};
  for (const t of Object.values(CATALOG.terms)) {
    if (t.member) names[t.member] = t.name;
    if (t.column_member && !(t.column_member in names)) names[t.column_member] = t.name;
  }
  return names;
}

// ---- reload without a page refresh -----------------------------------------

function flash(el, kind, text, ms) {
  el.className = 'sync ' + kind;
  el.textContent = text;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.className = 'sync'; el.textContent = ''; }, ms);
}

async function refreshOntology() {
  const btn = $('reload-btn'), status = $('sync-status');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Reloading…';
  try {
    const resp = await fetch('/api/ontology/refresh', {method: 'POST'});
    const body = await resp.json();
    if (!resp.ok || !body.catalog) throw new Error('reload failed');
    CATALOG = body.catalog;
    renderAll();
    flash(status, 'ok', '✓ Synced', 3000);
  } catch (e) {
    flash(status, 'bad', 'Reload failed: previous snapshot still active', 6000);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Reload Ontology';
  }
}

// ---- asking -----------------------------------------------------------------

const questionEl = $('question');

function growQuestion() {
  questionEl.style.height = 'auto';
  questionEl.style.height = Math.min(questionEl.scrollHeight, 200) + 'px';
  questionEl.style.overflowY = questionEl.scrollHeight > 200 ? 'auto' : 'hidden';
}

questionEl.addEventListener('input', growQuestion);
questionEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); askAgent(); }
});
$('domain-select').addEventListener('change', renderExamples);
$('example-chips').addEventListener('click', e => {
  const chip = e.target.closest('.chip');
  if (!chip) return;
  questionEl.value = chip.textContent;
  growQuestion();
  askAgent();
});

function clearQuestion() {
  questionEl.value = '';
  growQuestion();
  $('agent-result').innerHTML = '';
  questionEl.focus();
}

async function askAgent() {
  const question = questionEl.value.trim();
  const btn = $('ask-btn'), out = $('agent-result');
  if (!question || btn.disabled) return;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Thinking…';
  const started = Date.now();
  const tick = () => {
    const s = Math.round((Date.now() - started) / 1000);
    out.innerHTML = `<p class="muted"><span class="spinner"></span>Translating your question and running the query… ${s}s</p>`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  try {
    const resp = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question, domain: $('domain-select').value, region: $('region-select').value})
    });
    const body = await resp.json();
    clearInterval(timer);
    if (body.error) { out.innerHTML = `<div class="error">${esc(body.error)}</div>`; return; }
    showResult(out, body.generated_intent, body.result, body.chat_response);
  } catch (e) {
    clearInterval(timer);
    out.innerHTML = `<div class="error">Client-side error: ${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Ask Agent';
  }
}

// ---- result workspace: Results / Intent / Cube query tabs -------------------

const NUMERIC = /^-?\d+(\.\d+)?(e[+-]?\d+)?$/i;

function cell(v) {
  if (v == null) return '';
  if (typeof v === 'object') return JSON.stringify(v);
  const s = String(v);
  return NUMERIC.test(s) && s.includes('.') && s.split('.')[1].length > 4
    ? Number(s).toLocaleString(undefined, {maximumFractionDigits: 4}) : s;
}

function columnsOf(rows) {
  const cols = [];
  for (const r of rows) for (const k of Object.keys(r)) if (!cols.includes(k)) cols.push(k);
  return cols;
}

const TABLE_MAX_ROWS = 500;

function tableHtml(result) {
  const rows = result.data || [];
  if (!rows.length) return '<p class="muted">No rows matched.</p>';
  const cols = columnsOf(rows), names = memberNames();
  const shown = rows.slice(0, TABLE_MAX_ROWS);
  const numeric = cols.map(c => shown.every(r => r[c] == null || NUMERIC.test(String(r[c]))));
  const head = cols.map((c, i) => `<th class="${numeric[i] ? 'num' : ''}" title="${esc(c)}">${esc(names[c] || c)}</th>`).join('');
  const body = shown.map(r => '<tr>' + cols.map((c, i) =>
    `<td class="${numeric[i] ? 'num' : ''}">${esc(cell(r[c]))}</td>`).join('') + '</tr>').join('');
  const note = rows.length > shown.length ? `Showing ${shown.length} of ${rows.length} rows` : `${rows.length} row${rows.length === 1 ? '' : 's'}`;
  return `<div class="toolbar"><span class="muted">${note}</span><span class="spacer"></span>
      <button type="button" class="small" data-act="csv">Download CSV</button>
      <button type="button" class="small" data-act="json">Download JSON</button></div>
    <div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function codeHtml(key, value) {
  return `<div class="code"><button type="button" class="small copy" data-act="copy:${key}">Copy JSON</button>` +
    `<pre>${esc(JSON.stringify(value, null, 2))}</pre></div>`;
}

function toCsv(result) {
  const rows = result.data || [], cols = columnsOf(rows), names = memberNames();
  const q = v => { const s = v == null ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v));
                   return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  return [cols.map(c => q(names[c] || c)).join(','), ...rows.map(r => cols.map(c => q(r[c])).join(','))].join('\r\n');
}

function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); }
  catch (e) {
    const ta = document.createElement('textarea');
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }
  const label = btn.textContent;
  btn.textContent = 'Copied';
  setTimeout(() => { btn.textContent = label; }, 1500);
}

function showResult(container, intent, result, answer) {
  const isObj = result && typeof result === 'object';
  const ok = isObj && result.status === 'SUCCESS';
  let top = '';
  if (answer && ok) top = `<div class="answer">${esc(answer)}</div>`;
  else if (!ok) top = `<div class="error">${esc(isObj ? (result.error || result.status) : (answer || result))}</div>`;

  const data = {intent, cube: isObj ? result.cube_query : undefined, result};
  const tabs = [];
  if (ok) tabs.push({id: 'results', label: `Results (${result.row_count ?? (result.data || []).length}${result.row_limit_reached ? '+' : ''})`, html: tableHtml(result)});
  if (intent) tabs.push({id: 'intent', label: 'Intent', html: codeHtml('intent', intent)});
  if (data.cube) tabs.push({id: 'cube', label: 'Cube query', html: codeHtml('cube', data.cube)});
  if (result != null) tabs.push({id: 'raw', label: 'Raw response', html: codeHtml('result', result)});

  container.innerHTML = top + `<div class="card">` +
    `<div class="tabs" role="tablist">${tabs.map((t, i) =>
      `<button type="button" role="tab" class="tab${i ? '' : ' active'}" data-tab="${t.id}">${esc(t.label)}</button>`).join('')}</div>` +
    tabs.map((t, i) => `<div class="panel" data-panel="${t.id}"${i ? ' hidden' : ''}>${t.html}</div>`).join('') +
    `</div>`;

  container.onclick = e => {
    const tab = e.target.closest('.tab');
    if (tab) {
      container.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === tab));
      container.querySelectorAll('.panel').forEach(p => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
      return;
    }
    const act = e.target.closest('[data-act]');
    if (!act) return;
    const a = act.dataset.act;
    if (a === 'csv') download('ontotek-result.csv', toCsv(result), 'text/csv');
    else if (a === 'json') download('ontotek-result.json', JSON.stringify(result.data, null, 2), 'application/json');
    else if (a.startsWith('copy:')) copyText(JSON.stringify(data[a.slice(5)], null, 2), act);
  };
}

// ---- manual / advanced mode -------------------------------------------------

function inManualDomain(t) {
  const d = $('manual-domain').value;
  return !d || t.domain === d;
}

function termsOf(kind) {
  return Object.entries(CATALOG.terms).filter(([, t]) => t.kind === kind && inManualDomain(t));
}

function renderManual() {
  const checked = new Set([...document.querySelectorAll('#manual input[type=checkbox]:checked')].map(i => i.value));
  const row = ([id, t]) => `<label class="row"><input type="checkbox" value="${esc(id)}" data-kind="${t.kind}"` +
    `${checked.has(id) ? ' checked' : ''}> <code>${esc(id)}</code> <span class="dim">${esc(t.name)}</span></label>`;
  $('metric-list').innerHTML = termsOf('metric').map(row).join('') || '<em class="muted">none in this domain</em>';
  $('dim-list').innerHTML = termsOf('dimension').map(row).join('') || '<em class="muted">none in this domain</em>';
  document.querySelectorAll('.filter-row').forEach(r =>
    fillFilterRow(r, r.querySelector('.f-dim').value, r.querySelector('.f-val').value));
  syncIntent();
}

function fillFilterRow(row, dim, val) {
  const dimSel = row.querySelector('.f-dim'), valSel = row.querySelector('.f-val');
  dimSel.innerHTML = '<option value="">-- dimension --</option>' + termsOf('dimension')
    .filter(([, t]) => !t.display_only)
    .map(([id]) => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
  dimSel.value = dim;
  if (dimSel.value !== dim) { dimSel.value = ''; val = ''; }
  const t = CATALOG.terms[dimSel.value];
  const values = t ? t.values || [] : [];
  valSel.innerHTML = '<option value="">-- value --</option>' +
    values.map(v => `<option value="${esc(v)}">${esc(v)}</option>`).join('') +
    (val && !values.includes(val) ? `<option value="${esc(val)}">${esc(val)} (custom)</option>` : '') +
    (dimSel.value ? '<option value="__custom__">(type a custom value…)</option>' : '');
  valSel.value = val;
}

function addFilter() {
  const row = document.createElement('div');
  row.className = 'filter-row';
  row.innerHTML = '<select class="f-dim"></select><select class="f-val"></select>' +
    '<button type="button" class="link remove">remove</button>';
  $('filters').appendChild(row);
  fillFilterRow(row, '', '');
}

$('filters').addEventListener('change', e => {
  const row = e.target.closest('.filter-row');
  if (e.target.classList.contains('f-dim')) fillFilterRow(row, e.target.value, '');
  if (e.target.classList.contains('f-val') && e.target.value === '__custom__') {
    const custom = prompt('Enter a custom value to test (e.g. an invalid one):', '');
    fillFilterRow(row, row.querySelector('.f-dim').value, custom || '');
  }
  syncIntent();
});
$('filters').addEventListener('click', e => {
  if (e.target.classList.contains('remove')) { e.target.closest('.filter-row').remove(); syncIntent(); }
});
$('manual').addEventListener('change', e => { if (e.target.type === 'checkbox') syncIntent(); });
$('manual-domain').addEventListener('change', renderManual);
$('intent').addEventListener('input', validateIntent);

function syncIntent() {
  const ids = kind => [...document.querySelectorAll(`#manual input[data-kind=${kind}]:checked`)].map(i => i.value);
  const filters = [...document.querySelectorAll('.filter-row')].map(row => {
    const dimension = row.querySelector('.f-dim').value, value = row.querySelector('.f-val').value;
    return dimension && value && value !== '__custom__' ? {dimension, value} : null;
  }).filter(Boolean);
  $('intent').value = JSON.stringify({metrics: ids('metric'), dimensions: ids('dimension'), filters}, null, 2);
  validateIntent();
}

// Checks the intent against the loaded ontology. Errors (not JSON, wrong
// shape) block Run; warnings (unknown id, other domain, unlisted value) don't,
// so invalid values can still be sent on purpose to test the server.
function validateIntent() {
  const out = $('intent-check'), issues = [];
  let intent;
  try { intent = JSON.parse($('intent').value); }
  catch (e) { out.innerHTML = `<div class="check bad">✗ Not valid JSON: ${esc(e.message)}</div>`; return false; }
  if (!intent || typeof intent !== 'object' || Array.isArray(intent)) {
    issues.push(['bad', 'The intent must be an object with "metrics", "dimensions" and "filters".']);
  } else {
    const domain = $('manual-domain').value;
    const list = k => Array.isArray(intent[k]) ? intent[k] : [];
    for (const k of Object.keys(intent))
      if (!['metrics', 'dimensions', 'filters'].includes(k)) issues.push(['warn', `Unknown key "${k}".`]);
    for (const k of ['metrics', 'dimensions', 'filters'])
      if (k in intent && !Array.isArray(intent[k])) issues.push(['bad', `"${k}" must be a list.`]);
    const check = (id, kind, where) => {
      const t = CATALOG.terms[id];
      if (!t) issues.push(['warn', `${where}: "${id}" is not in the ontology.`]);
      else if (kind && t.kind !== kind) issues.push(['warn', `${where}: "${id}" is a ${t.kind}, not a ${kind}.`]);
      else if (domain && t.domain !== domain) issues.push(['warn', `${where}: "${id}" belongs to ${t.domain}, not ${domain}.`]);
    };
    list('metrics').forEach(id => check(id, 'metric', 'metrics'));
    list('dimensions').forEach(id => check(id, 'dimension', 'dimensions'));
    list('filters').forEach(f => {
      if (!f || typeof f.dimension !== 'string' || f.value == null) {
        issues.push(['bad', 'Each filter needs a "dimension" and a "value".']);
        return;
      }
      check(f.dimension, null, 'filters');
      const t = CATALOG.terms[f.dimension];
      if (t && t.kind === 'dimension' && t.values && t.values.length && !t.values_truncated && !t.values.includes(String(f.value)))
        issues.push(['warn', `filters: "${f.value}" is not a listed value of ${f.dimension} (the server may still resolve case, prefix or alias).`]);
    });
  }
  out.innerHTML = issues.length
    ? issues.map(([k, m]) => `<div class="check ${k}">${k === 'bad' ? '✗' : '⚠'} ${esc(m)}</div>`).join('')
    : '<div class="check ok">✓ Intent matches the ontology</div>';
  return !issues.some(([k]) => k === 'bad');
}

async function runIntent() {
  const out = $('manual-result');
  if (!validateIntent()) { out.innerHTML = '<div class="error">Fix the errors above before running.</div>'; return; }
  const intentText = $('intent').value;
  out.innerHTML = '<p class="muted"><span class="spinner"></span>Running…</p>';
  try {
    const resp = await fetch('/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({intent_json: intentText})
    });
    const text = await resp.text();
    let result;
    try { result = JSON.parse(text); } catch (e) { result = text; }
    showResult(out, JSON.parse(intentText), result, null);
  } catch (e) {
    out.innerHTML = `<div class="error">Client-side error: ${esc(e.message)}</div>`;
  }
}

renderAll();
addFilter();
syncIntent();
growQuestion();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type="text/html; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, render_page())
        elif self.path == "/schema":
            onto = ontotek_server.get_ontology()
            self._send(200, json.dumps({
                "version": onto["version"],
                "loaded_at": onto["loaded_at"],
                "metrics": onto["metrics"],
                "dimensions": onto["dimensions"],
            }, indent=2), "application/json")
        else:
            self._send(404, "Not found")

    def do_POST(self):
        if self.path == "/api/ontology/refresh":
            try:
                onto = ontotek_server.refresh_ontology()
                self._send(200, json.dumps({
                    "version": onto["version"],
                    "loaded_at": onto["loaded_at"],
                    "metrics": len(onto["metrics"]),
                    "dimensions": len(onto["dimensions"]),
                    "catalog": ui_catalog(onto),
                }), "application/json")
            except Exception:
                self._send(500, json.dumps({"error": traceback.format_exc()}), "application/json")
        elif self.path == "/run":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            result = ontotek_server.compile_and_execute_intent(body.get("intent_json", "{}"))
            self._send(200, result, "application/json")
        elif self.path == "/ask":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            question = body.get("question", "")
            try:
                # A missing domain/region means the agent's defaults.
                intent = ontotek_agent.build_intent_from_question(
                    question, domain=body.get("domain"), region=body.get("region"))
                intent_dict = intent.model_dump()
                raw_result = ontotek_server.compile_and_execute_intent(json.dumps(intent_dict))
                try:
                    result = json.loads(raw_result)
                except json.JSONDecodeError:
                    result = raw_result  # e.g. the plain-string "OntoTek Error: ..." rejection

                if isinstance(result, dict):
                    try:
                        chat_response = ontotek_agent.synthesize_answer(question, result)
                    except Exception:
                        # Raw result/intent are still shown even if the synthesis
                        # call itself fails (Ollama down, etc.) — degrade gracefully
                        # rather than losing an otherwise-successful query.
                        chat_response = None
                else:
                    chat_response = result  # already a plain-English rejection message

                self._send(200, json.dumps({
                    "generated_intent": intent_dict,
                    "result": result,
                    "chat_response": chat_response,
                }), "application/json")
            except Exception:
                self._send(200, json.dumps({"error": traceback.format_exc()}), "application/json")
        else:
            self._send(404, "Not found")

    def log_message(self, fmt, *args):
        pass  # keep stdout quiet


if __name__ == "__main__":
    # "0.0.0.0", not "localhost" -- inside a container, binding to localhost
    # only accepts connections from within the container's own network
    # namespace, so a published port (docker-compose.yml's app service)
    # would have nothing listening on the external interface to forward to.
    httpd = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"OntoTek test UI running at http://localhost:{PORT}")
    httpd.serve_forever()
