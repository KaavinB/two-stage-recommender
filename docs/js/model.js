// The model page and, when the page is served by the recommender, its live API explorer.

import { byId, OPENING_ROUND_ID, SOURCES, state } from "./state.js";
import { colourLine, esc, garment, lowerFirst, number, pieces, priceLabel, productTitle, shopperName } from "./format.js";

const API_TIMEOUT_MS = 2500;

const STEP_LABELS = {
  lookup_history: "Look up history",
  user_tower: "User tower",
  faiss_search: "FAISS search",
  blend_candidates: "Blend candidates",
  build_features: "Build 26 features",
  rank_and_sort: "XGBoost rank",
  total: "Total",
};
const METHOD_LABELS = {
  "v2 Two-stage ranker (26 feat)": "This AI",
  "v1 Two-stage ranker (23 feat)": "An earlier version of it",
  "Repeat + popularity": "Buy it again, then best sellers",
  "Recent popularity (7d)": "Best sellers for everyone",
  "Spark MLlib ALS": "Matrix factorisation (Spark ALS)",
  "Two-tower retrieval (v2)": "You may also like, on its own",
};

function barsMarkup(values, highlight, format) {
  const rows = Object.entries(values).sort(([, a], [, b]) => b - a);
  const longest = rows.length ? rows[0][1] : 1;
  return `
    <dl class="bars">
      ${rows
        .map(
          ([name, value]) => `
          <div class="${name === highlight ? "is-ours" : ""}">
            <dt>${esc(METHOD_LABELS[name] || name)}</dt>
            <dd>${format(value)}<span class="bar" style="width:${((100 * value) / longest).toFixed(1)}%"></span></dd>
          </div>`,
        )
        .join("")}
    </dl>`;
}

function tableMarkup(title, head, rows) {
  return `
    <section>
      <h3>${esc(title)}</h3>
      <div class="table-wrap">
        <table class="figures">
          <thead><tr>${head.map((cell) => `<th scope="col">${esc(cell)}</th>`).join("")}</tr></thead>
          <tbody>${rows.map(([name, ...cells]) => `<tr><th scope="row">${esc(name)}</th>${cells.map((cell) => `<td>${esc(cell)}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>
      </div>
    </section>`;
}

export function renderResults() {
  const bench = state.data.benchmarks || {};
  const ndcg = bench.test_ndcg_at_10;
  const target = byId("results");
  if (!ndcg) {
    target.innerHTML = '<p class="muted">This build has no <code>results_summary.json</code>. The README lists the measured results.</p>';
    return;
  }
  const ours = (ndcg.highlight || []).at(-1);
  const reference = ndcg.values[ndcg.lift_reference];
  const lift = ours && reference ? Math.round((ndcg.values[ours] / reference - 1) * 100) : 0;
  target.innerHTML = `
    ${barsMarkup(ndcg.values, ours, (value) => value.toFixed(4))}
    ${lift > 0 ? `<p>This AI scores ${lift}% higher than the best simple rule, which repeats past purchases and fills up with best sellers.</p>` : ""}`;
  renderMeasurements(bench);
}

function renderMeasurements(bench) {
  const recall = bench.val_recall_at_100;
  const steps = Object.entries(bench.step_latency || {});
  const runs = Object.entries(bench.http_latency || {});
  byId("measurements").innerHTML = [
    recall &&
      `<section>
        <h3>Recall@100, validation week</h3>
        ${barsMarkup(recall.values, (recall.highlight || []).at(-1), (value) => `${(100 * value).toFixed(1)}%`)}
      </section>`,
    steps.length &&
      tableMarkup(
        "One request, step by step",
        ["Milliseconds", "p50", "p95"],
        steps.map(([step, ms]) => [STEP_LABELS[step] || step, ms.p50_ms.toFixed(3), ms.p95_ms.toFixed(3)]),
      ),
    runs.length &&
      tableMarkup(
        "Over HTTP",
        ["Milliseconds", "p50", "p95", "p99", "Requests per second"],
        runs.map(([run, ms]) => [run, ms.p50_ms, ms.p95_ms, ms.p99_ms, ms.requests_per_s.toFixed(1)]),
      ),
  ]
    .filter(Boolean)
    .join("");
}

export function renderShopperNotes() {
  const { meta } = state.data;
  const opener = state.rounds.find((round) => round.round_id === OPENING_ROUND_ID);
  const percent = (share) => `${Math.round(share * 100)}%`;
  byId("shopper-notes").innerHTML = `
    <p>${number.format(meta.n_rounds)} rounds sampled from ${number.format(meta.test_shoppers)} shoppers active in the test week. Each round pairs one purchased item with three unpurchased candidates from the same shortlist.</p>
    <p>Rounds are balanced across easy and hard cases (${percent(meta.ai_round_accuracy)} AI accuracy, ${percent(meta.pop_round_accuracy)} best-seller accuracy), so use the NDCG@10 benchmarks above to evaluate the model.</p>
    <p>Shoppers are anonymised sequentially; no customer ids are exported.${opener ? ` New visits begin on ${esc(lowerFirst(shopperName(opener)))}.` : ""}</p>`;
}

export function renderExamples() {
  document.querySelectorAll("[data-example]").forEach((photo) => {
    const source = SOURCES.find(({ key }) => key === photo.dataset.example);
    const cards = state.rounds.flatMap((round) => round.candidates);
    const article = state.articles.get(source.example) || cards.find((card) => card.sources.includes(source.key));
    if (article) photo.innerHTML = garment(article, { hd: true, loading: "lazy" });
  });
}

let apiChecked = false;

async function fetchJson(url, timeoutMs) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { signal: controller.signal, headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } finally {
    window.clearTimeout(timer);
  }
}

async function checkApi() {
  if (apiChecked) return;
  apiChecked = true;
  const status = byId("api-status");
  try {
    const health = await fetchJson("health", API_TIMEOUT_MS);
    if (!health || health.status !== "ok") throw new Error("not the recommender");
  } catch (error) {
    status.textContent = "This copy of the page has no live model.";
    byId("api-offline").hidden = false;
    return;
  }
  status.textContent = "Connected to the live model.";
  byId("api-live").hidden = false;
  try {
    renderSamples(await fetchJson("customers/sample?limit=6", API_TIMEOUT_MS * 4));
  } catch (error) {
    byId("api-samples").innerHTML = `<p class="muted">Sample customers did not load (${esc(error.message)}).</p>`;
  }
}

function renderSamples(sample) {
  const group = (title, ids) =>
    ids && ids.length
      ? `<h4>${title}</h4><ul>${ids.map((id) => `<li><button type="button" class="link" data-customer="${esc(id)}"><code>${esc(id)}</code></button></li>`).join("")}</ul>`
      : "";
  byId("api-samples").innerHTML = group("Customers with past orders", sample.warm) + group("Customers without past orders", sample.cold_start);
}

function timingsMarkup(timings, roundTripMs) {
  const steps = Object.keys(STEP_LABELS).filter((step) => step in timings);
  const longest = Math.max(...steps.map((step) => timings[step])) || 1;
  return `
    <dl class="bars">
      ${steps
        .map(
          (step) => `
          <div class="is-ours">
            <dt>${STEP_LABELS[step]}</dt>
            <dd>${timings[step].toFixed(3)} ms<span class="bar" style="width:${((100 * timings[step]) / longest).toFixed(1)}%"></span></dd>
          </div>`,
        )
        .join("")}
    </dl>
    <p class="muted">Round trip from this browser: ${roundTripMs.toFixed(1)} ms</p>`;
}

// The API's catalogue fields for the article, with the game's own copy on top when the piece is
// also in the game. Null when neither knows more than the id, as with a bundle built before
// item metadata existed.
function catalogueArticle(articleId, details) {
  const fromApi = details && details.article_id === articleId ? details : {};
  const article = { ...fromApi, ...state.articles.get(articleId), article_id: articleId };
  return article.prod_name || article.detail_desc || article.product_type_name ? article : null;
}

function itemMarkup(articleId, details) {
  const article = catalogueArticle(articleId, details);
  if (!article) {
    return `<li class="is-bare"><div><p>Art. no. ${esc(articleId)}</p><p class="muted">Not one of the pieces in the game</p></div></li>`;
  }
  const lines = [colourLine(article), article.department_name, `Art. no. ${articleId}`].filter(Boolean);
  const price = priceLabel(article);
  return `
    <li>
      <div class="photo">${garment(article, { loading: "lazy" })}</div>
      <div>
        <p>${esc(productTitle(article))}</p>
        ${price ? `<p class="strong">${esc(price)}</p>` : ""}
        ${lines.map((line) => `<p class="muted">${esc(line)}</p>`).join("")}
      </div>
    </li>`;
}

async function recommend(customerId, k) {
  const target = byId("api-result");
  target.innerHTML = '<p class="muted">Loading</p>';
  const started = performance.now();
  try {
    const body = await fetchJson(
      `recommend/${encodeURIComponent(customerId)}?k=${k}&include_timings=true&include_metadata=true`,
      API_TIMEOUT_MS * 4,
    );
    const roundTripMs = performance.now() - started;
    const details = Array.isArray(body.item_details) ? body.item_details : [];
    const items = body.items.map((articleId, i) => itemMarkup(articleId, details[i])).join("");
    const source =
      body.source === "ranked" ? "ranked for this customer" : "from last week's best sellers, because this id has no past orders";
    target.innerHTML = `
      <p>${pieces(body.items.length)} ${source}.</p>
      ${body.timings_ms ? timingsMarkup(body.timings_ms, roundTripMs) : ""}
      <ol class="bag-lines">${items}</ol>`;
  } catch (error) {
    target.innerHTML = `<p>The request failed (${esc(error.message)}). Try again.</p>`;
  }
}

export function wireApi() {
  const form = byId("api-form");
  byId("developers").addEventListener("toggle", checkApi);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const id = form.elements["customer-id"].value.trim();
    if (id) recommend(id, form.elements.k.value);
  });
  byId("api-samples").addEventListener("click", (event) => {
    const sample = event.target.closest("[data-customer]");
    if (!sample) return;
    form.elements["customer-id"].value = sample.dataset.customer;
    recommend(sample.dataset.customer, form.elements.k.value);
  });
}
