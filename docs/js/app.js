/*
  Next Week's Bag: the game, the bag, the model page and the live API explorer.

  Works the same on GitHub Pages and behind FastAPI: every request is relative to the page,
  and the API explorer only appears when GET health answers like the recommender does.

  This entry point plays the rounds and wires the page. Modules only import modules listed
  before them: daily, state, format, reveal, then demo, drawers, model, shap and share, then this one.
*/

import {
  boughtCard,
  byId,
  cancelAutoSort,
  countOf,
  currentRound,
  dailyDeal,
  dailyIsStale,
  dealFinished,
  dom,
  drawDeal,
  hasSeenOnboarding,
  indexRounds,
  markOnboarded,
  MODES,
  openingOrder,
  parkDeal,
  phone,
  productAt,
  readMode,
  readProgress,
  reducedMotion,
  resultFor,
  saveGame,
  SOURCES,
  state,
  topCard,
  unparkDeal,
} from "./state.js";
import {
  bagTotal,
  cardLabel,
  colourLine,
  esc,
  garment,
  labelsFor,
  nameAmongFour,
  number,
  onPhotoError,
  ordinal,
  pieces,
  preloadRound,
  priceLabel,
  productTitle,
  shopperName,
  shopperNote,
  sourcesMarkup,
  styleCode,
  times,
  verdict,
  watchHdPhotos,
  wireNetworkHint,
} from "./format.js";
import { cancelReveal, clearTagsOfDock, hasJustLanded, revealTags, ROUND_GAPS_MS, settleReveal, tickCount } from "./reveal.js";
import { canDemo, offerDemo, onDemoKeydown, wireDemo } from "./demo.js";
import { openBagDetails, openChoiceDetails, openDetails, renderLegend, wireDrawers } from "./drawers.js";
import { renderExamples, renderResults, renderShopperNotes, wireApi } from "./model.js";
import { driverScale, driversMarkup } from "./shap.js";
import { copyText, resultText } from "./share.js";

const DATA_URL = "game_data.json";
const PHOTO_MANIFEST_URL = "images/manifest.json";
const HD_MANIFEST_URL = "images/hd/manifest.json";
const SLOW_DATA_MS = 1200;
const SORT_MS = 360;
const DRAWER_MS = 280;
const AUTO_SORT_DELAY_MS = 650;
const COPIED_MS = 2500;
const COPY_FAILED = "Could not copy automatically. Copy the text below.";
const SITE_URL = document.querySelector('meta[property="og:url"]')?.content || window.location.href.split("#")[0];

const SORTS = [
  { key: "dealt", label: "As dealt", value: (card, index) => index },
  { key: "recommender", label: "AI rank", value: (card) => card.xgb_rank_in_round },
  { key: "popular", label: "Best sellers", value: (card) => card.pop_rank_in_round },
];

// Controls that do something of their own on Enter, so it must not also move the round on.
const OWN_ENTER = '[data-action], [data-open], [role="tab"], .past, a, summary';

const listNames = new Intl.ListFormat("en-GB", { type: "conjunction" });

const viewHash = () => window.location.hash.toLowerCase();

// A link to #daily opens on today's Daily 8, whichever mode was played last. It is read before
// the tabs are wired, because selecting a tab rewrites the hash, and kept until the game loads.
let dailyLinked = viewHash() === "#daily";

function startDeal() {
  if (state.deal.length) graduate();
  state.deal = state.mode === "daily" ? dailyDeal() : drawDeal();
  state.position = 0;
  state.results = [];
  renderRound();
  saveGame();
  window.scrollTo(0, 0);
}

// A saved deal comes back where it was left: on the bag page, on an open round, or on a round
// already answered, shown settled with every tag in place.
function showDeal(saved) {
  if (!saved) {
    startDeal();
    return;
  }
  state.deal = saved.deal;
  state.position = saved.position;
  state.results = saved.results;
  if (state.mode === "daily") state.dailyDate = saved.date;
  if (dealFinished()) {
    renderBagPage();
    return;
  }
  renderRound();
  if (saved.choice !== null) showAnswered(saved.choice);
}

// The pick of a round still revealing is already recorded, so leaving the reveal unplayed loses
// nothing: the round comes back settled. The switch stays where it was on screen.
function switchMode(mode) {
  if (mode === state.mode) return;
  const before = dom.stage.querySelector(".modes")?.getBoundingClientRect().top ?? 0;
  const fromSwitch = Boolean(document.activeElement?.closest(".modes"));
  cancelReveal();
  graduate();
  parkDeal();
  state.mode = mode;
  showDeal(unparkDeal(mode));
  saveGame();
  syncHash();
  const modes = dom.stage.querySelector(".modes");
  window.scrollTo(0, Math.max(0, modes.getBoundingClientRect().top + window.scrollY - before));
  (fromSwitch ? modes.querySelector(":checked") : dom.stage.querySelector("h1")).focus({ preventScroll: true });
}

// A Daily 8 left open past midnight gives way to the new day's as soon as the player is back.
function refreshDaily() {
  if (!dailyIsStale() || !state.deal.length || document.querySelector("dialog[open]")) return;
  cancelReveal();
  startDeal();
}

function modesMarkup() {
  const options = MODES.map(
    ({ key, label }) =>
      `<label class="mode"><input type="radio" name="mode" value="${key}"${key === state.mode ? " checked" : ""}><span>${label}</span></label>`,
  ).join("");
  return `<div class="modes" role="radiogroup" aria-label="Mode">${options}</div>`;
}

function updateCounts() {
  const count = state.results.length;
  dom.bagCount.textContent = count;
  dom.bagButton.setAttribute("aria-label", `Your bag, ${pieces(count)}`);
  const you = byId("status-you");
  if (!you) return;
  you.textContent = countOf("you");
  byId("status-recommender").textContent = countOf("recommender");
}

function renderRail(round) {
  const history = round.history
    .map(
      (article, i) => `
      <li>
        <button type="button" class="past" data-past="${i}" aria-haspopup="dialog">
          <span class="photo">${garment(article)}</span>
          <span class="past-text">
            <span class="past-title">${esc(productTitle(article))}</span>
            <span class="past-colour">${esc(colourLine(article))}</span>
          </span>
        </button>
      </li>`,
    )
    .join("");
  dom.rail.innerHTML = `
    <div class="rail-inner">
      <h2 class="shopper">${esc(shopperName(round))}</h2>
      <p class="shopper-note">${esc(shopperNote(round.shopper))}</p>
      <h3 class="rail-label">Recently bought</h3>
      <ul class="history">${history}</ul>
    </div>`;
}

function productMarkup(card, index) {
  return `
    <li class="product" data-index="${index}">
      <div class="card">
        <div class="photo">${garment(card, { hd: true })}</div>
        <span class="pick-bar" aria-hidden="true">Pick this one</span>
        <p class="labels" aria-hidden="true"></p>
        <button type="button" class="card-pick" aria-label="${esc(cardLabel(card, index, []))}">
          <span class="card-title">${esc(productTitle(card))}</span>
          <span class="card-price">${esc(priceLabel(card))}</span>
          <span class="card-colour">${esc(colourLine(card))}</span>
        </button>
        <button type="button" class="card-details" data-action="details" aria-haspopup="dialog" aria-label="Details, piece ${index + 1} of 4: ${esc(productTitle(card))}">
          <span>Details</span>
          <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 10v12M10 16h12"/></svg>
        </button>
      </div>
      <dl class="metrics" hidden></dl>
    </li>`;
}

function resetWhy() {
  cancelAutoSort();
  state.whyOpen = false;
  state.sourcesOn = new Set(SOURCES.map((source) => source.key));
  state.sortBy = "dealt";
}

function renderRound() {
  const round = currentRound();
  state.choice = null;
  cancelReveal();
  resetWhy();
  dom.play.classList.remove("is-bag");
  dom.rail.hidden = false;
  renderRail(round);
  dom.stage.innerHTML = `
    <div class="toolbar">
      <h1 class="question" tabindex="-1">Which piece did they buy next?</h1>
      ${modesMarkup()}
      <dl class="status">
        <div><dt>Shopper</dt><dd>${state.position + 1} of ${state.deal.length}</dd></div>
        <div><dt>You</dt><dd id="status-you">0</dd></div>
        <div><dt>AI</dt><dd id="status-recommender">0</dd></div>
      </dl>
    </div>
    <div class="board">
      <ol class="wall">${round.candidates.map(productMarkup).join("")}</ol>
      <div class="dock">
        <div class="verdict">
          <div class="verdict-copy" aria-live="polite"></div>
        </div>
        <div class="why" id="why" role="group" aria-label="Filter and sort the four pieces" hidden></div>
      </div>
    </div>`;
  updateCounts();
  watchHdPhotos(dom.stage);
  preloadRound(state.rounds[state.deal[state.position + 1]]);
}

// Fades the past orders that were no help, so the ones that gave the answer away stand out.
function showClue(round) {
  const bought = styleCode(boughtCard(round));
  if (!round.history.some((article) => styleCode(article) === bought)) return;
  dom.rail.querySelectorAll(".past").forEach((past, i) => {
    past.classList.toggle("is-faded", styleCode(round.history[i]) !== bought);
  });
}

function emphasise(action) {
  dom.stage.querySelectorAll(".verdict .button").forEach((button) => {
    button.classList.toggle("button-secondary", button.dataset.action !== action);
  });
}

function autoSort() {
  byId("why").querySelector('[name="sort"][value="recommender"]').checked = true;
  onWhyChange();
}

// The first real shopper comes with a few cues. They go for good once the player moves on, but
// not while the demo is still to come, since nothing is saved before it.
function graduate() {
  if (!state.firstShopper || state.demoDue) return;
  state.firstShopper = false;
  markOnboarded();
}

function setVerdict({ headline, note }) {
  dom.stage.querySelector(".verdict-copy").innerHTML = `<h2>${esc(headline)}</h2><p>${esc(note)}</p>`;
}

function placesOf(round, index) {
  return {
    you: index,
    ai: round.candidates.indexOf(topCard(round, "xgb_rank_in_round")),
    bought: round.candidates.indexOf(boughtCard(round)),
  };
}

// The result is recorded and saved at once and shown on the last beat, so no interruption or
// reload can lose it.
function choose(index, { fromKeyboard = false, fromDrawer = false } = {}) {
  if (state.choice !== null) return;
  const round = currentRound();
  const focused = document.activeElement;
  const [aiGap, boughtGap] = ROUND_GAPS_MS;
  state.choice = index;
  state.results.push(resultFor(round, index));
  saveGame();
  revealTags(
    dom.stage.querySelector(".board"),
    placesOf(round, index),
    [fromDrawer ? DRAWER_MS + aiGap : aiGap, boughtGap],
    (tag) => {
      if (tag === "you") clearTagsOfDock(".photo");
      if (tag !== "bought") return;
      showResult(round, index);
      if (fromKeyboard && document.activeElement === focused) {
        dom.stage.querySelector('[data-action="next"]').focus({ preventScroll: true });
      }
    },
  );
}

function showAnswered(index) {
  const round = currentRound();
  state.choice = index;
  revealTags(
    dom.stage.querySelector(".board"),
    placesOf(round, index),
    ROUND_GAPS_MS,
    (tag) => {
      if (tag === "bought") showResult(round, index, { quiet: true });
    },
    { instant: true },
  );
}

function showResult(round, index, { quiet = false } = {}) {
  round.candidates.forEach((card, i) => {
    const facts = [card.is_purchased && "bought", i === index && "your pick", card.xgb_rank_in_round === 1 && "AI pick"];
    productAt(i).querySelector(".card-pick").setAttribute("aria-label", cardLabel(card, i, facts));
  });
  setVerdict(verdict(round, index));
  const last = state.position + 1 === state.deal.length;
  dom.stage.querySelector(".verdict").insertAdjacentHTML(
    "beforeend",
    `<button type="button" class="button" data-action="why" aria-expanded="false" aria-controls="why">See why</button>
     <button type="button" class="button" data-action="next">${last ? "See your bag" : "Next shopper"}</button>`,
  );
  state.nudgeWhy = state.firstShopper;
  emphasise(state.nudgeWhy ? "why" : "next");
  if (state.firstShopper) showClue(round);
  updateCounts();
  if (quiet) return;
  const { you, recommender } = state.results.at(-1);
  [dom.bagCount, you && byId("status-you"), recommender && byId("status-recommender")].filter(Boolean).forEach(tickCount);
  clearTagsOfDock();
}

function next() {
  if (state.choice === null || state.reveal) return;
  graduate();
  state.position += 1;
  if (dealFinished()) {
    renderBagPage();
  } else {
    renderRound();
    dom.stage.querySelector(".question").focus({ preventScroll: true });
  }
  saveGame();
  window.scrollTo(0, 0);
}

function historyMarkup(card) {
  const s = card.signals;
  const match = [
    ["This piece", s.ci_buy_cnt],
    ["This style", s.ci_same_product_code_cnt],
    ["This type", s.ci_same_product_type_cnt],
  ].find(([, n]) => n > 0);
  const colour = s.ci_same_colour_group_cnt;
  if (!match) {
    return `<span>${colour ? `This colour, ${times(colour)}` : "Nothing similar"}</span>`;
  }
  const [label, count] = match;
  return `<span>${label}, ${times(count)}</span>${colour ? `<small>This colour, ${times(colour)}</small>` : ""}`;
}

function metricsMarkup(round, card) {
  const pace = card.signals.item_trend_7d_28d;
  const drivers = driversMarkup(card, driverScale(round.candidates));
  const rows = [
    ["Ranked", `<span>${ordinal(card.xgb_rank_in_round)} of 4</span><small>${ordinal(card.xgb_rank_overall)} of ${round.pool_size} overall</small>`],
    ["Found in", sourcesMarkup(card)],
    ["Sold last week", `<span>${number.format(card.signals.item_cnt_7d)}</span>${pace == null ? "" : `<small>${pace.toFixed(1)} times its 4-week pace</small>`}`],
    ["In their history", historyMarkup(card)],
    drivers && ["Score drivers", drivers],
  ];
  return rows
    .filter(Boolean)
    .map(([term, detail]) => `<div><dt>${term}</dt><dd>${detail}</dd></div>`)
    .join("");
}

function whyMarkup(round) {
  const filters = SOURCES.map((source) => {
    const count = round.candidates.filter((card) => card.sources.includes(source.key)).length;
    return `<label class="check"><input type="checkbox" name="source" value="${source.key}"${count ? " checked" : " disabled"}><span>${source.label} (${count})</span></label>`;
  }).join("");
  const sorts = SORTS.map(
    (sort) => `<label class="sort"><input type="radio" name="sort" value="${sort.key}"${sort.key === state.sortBy ? " checked" : ""}><span>${sort.label}</span></label>`,
  ).join("");
  return `
    <fieldset><legend>Found in</legend>${filters}</fieldset>
    <fieldset><legend>Sort by</legend>${sorts}</fieldset>
    <button type="button" class="link" data-action="reset-why" disabled>Reset</button>`;
}

function setWhyOpen(open) {
  const round = currentRound();
  const board = dom.stage.querySelector(".board");
  const panel = byId("why");
  const toggle = dom.stage.querySelector('[data-action="why"]');
  if (!open) sortWall("dealt", false);
  resetWhy();
  state.whyOpen = open;
  board.classList.toggle("is-why", open);
  panel.hidden = !open;
  panel.innerHTML = open ? whyMarkup(round) : "";
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "Close" : "See why";
  round.candidates.forEach((card, i) => {
    const metrics = productAt(i).querySelector(".metrics");
    metrics.hidden = !open;
    metrics.innerHTML = open ? metricsMarkup(round, card) : "";
  });
  applyFilters();
  if (!open) return;
  scrollToWhy();
  if (!state.nudgeWhy) return;
  state.nudgeWhy = false;
  emphasise("next");
  if (!reducedMotion.matches) state.autoSortTimer = window.setTimeout(autoSort, AUTO_SORT_DELAY_MS);
}

// Brings the numbers into view while keeping as much of the garments on screen as will fit.
function scrollToWhy() {
  const wall = dom.stage.querySelector(".wall").getBoundingClientRect();
  const photo = dom.stage.querySelector(".product .photo").getBoundingClientRect();
  const end = phone.matches ? dom.stage.getBoundingClientRect().bottom : wall.bottom;
  const furthest = phone.matches ? wall.top : photo.bottom - photo.height / 3;
  const top = Math.min(end - window.innerHeight, furthest);
  if (top > 0) window.scrollBy({ top, behavior: reducedMotion.matches ? "auto" : "smooth" });
}

function applyFilters() {
  const round = currentRound();
  const isMissed = (card) => !card.sources.some((key) => state.sourcesOn.has(key));
  round.candidates.forEach((card, i) => {
    const product = productAt(i);
    product.classList.toggle("is-missed", isMissed(card));
    product.querySelector(".labels").innerHTML = labelsFor(card, i === state.choice, isMissed(card));
    product.querySelectorAll("[data-source]").forEach((node) => {
      node.classList.toggle("is-off", !state.sourcesOn.has(node.dataset.source));
    });
  });
  if (!state.whyOpen) {
    setVerdict(verdict(round, state.choice));
    return;
  }
  const off = SOURCES.filter((source) => !state.sourcesOn.has(source.key)).map((source) => source.label);
  setVerdict({
    headline: `Why the AI picked the ${nameAmongFour(topCard(round, "xgb_rank_in_round"), round)}`,
    note: filterNote(round, round.candidates.filter(isMissed), off),
  });
  dom.stage.querySelector('[data-action="reset-why"]').disabled = !off.length && state.sortBy === "dealt";
}

function filterNote(round, missed, off) {
  if (!off.length) return "Untick a list to see which pieces it would have missed.";
  if (missed.length === 4) return "All four are missed, so there is nothing left to rank.";
  const without = `Without ${listNames.format(off)}`;
  if (!missed.length) return `${without}, all four are still found in another list.`;
  const bought = missed.some((card) => card.is_purchased) ? ", including the piece they bought" : "";
  return `${without}, ${missed.length} of the 4 ${missed.length === 1 ? "is" : "are"} missed${bought}.`;
}

function onWhyChange() {
  cancelAutoSort();
  const checked = (name) => Array.from(byId("why").querySelectorAll(`input[name="${name}"]:checked`), (input) => input.value);
  const empty = SOURCES.filter((source) => !currentRound().candidates.some((card) => card.sources.includes(source.key)));
  state.sourcesOn = new Set([...checked("source"), ...empty.map((source) => source.key)]);
  sortWall(checked("sort")[0], !reducedMotion.matches);
  applyFilters();
}

function resetFilters() {
  byId("why").querySelectorAll("input").forEach((input) => {
    input.checked = !input.disabled && (input.type === "checkbox" || input.value === "dealt");
  });
  onWhyChange();
  dom.stage.querySelector('[data-action="why"]').focus({ preventScroll: true });
}

// Reorders the DOM rather than only the pixels, so tab and reading order match the screen.
function sortWall(key, animate) {
  if (key === state.sortBy) return;
  state.sortBy = key;
  const { candidates } = currentRound();
  const { value } = SORTS.find((sort) => sort.key === key);
  const wall = dom.stage.querySelector(".wall");
  const products = Array.from(wall.children);
  const place = (product) => value(candidates[product.dataset.index], Number(product.dataset.index));
  const before = new Map(products.map((product) => [product, product.getBoundingClientRect()]));
  products.forEach((product) => product.getAnimations().forEach((animation) => animation.cancel()));
  products.sort((a, b) => place(a) - place(b));
  wall.append(...products);
  if (!animate) return;
  products.forEach((product) => {
    const from = before.get(product);
    const to = product.getBoundingClientRect();
    if (from.left === to.left && from.top === to.top) return;
    product.animate([{ transform: `translate(${from.left - to.left}px, ${from.top - to.top}px)` }, { transform: "none" }], {
      duration: SORT_MS,
      easing: "cubic-bezier(0.2, 0, 0, 1)",
    });
  });
}

function onStageClick(event) {
  // The mode switch acts on its change event and puts the whole round away, so a press on it is
  // not one aimed at the reveal.
  if (event.target.closest(".modes")) return;
  const product = event.target.closest(".product");
  const name = event.target.closest("[data-action]")?.dataset.action;
  const index = Number(product?.dataset.index);
  // The second half of a double click lands after the screen has changed and must not count.
  if ((product || name === "next") && event.detail > 1) return;
  if (state.reveal && name !== "details") {
    settleReveal();
    return;
  }
  if (hasJustLanded()) return;
  if (product) {
    if (name === "details" || state.choice !== null) openChoiceDetails(index);
    else choose(index, { fromKeyboard: event.detail === 0 });
  } else if (name === "next") next();
  else if (name === "why") setWhyOpen(!state.whyOpen);
  else if (name === "reset-why") resetFilters();
  else if (name === "new-deal") startDeal();
  else if (name === "free-play") switchMode("free");
  else if (name === "copy-result") copyResult(event.target.closest("[data-action]"));
  else if (name === "retry") load();
  else if (name === "review") openBagDetails(Number(event.target.closest("[data-result]").dataset.result));
}

function onStageChange(event) {
  if (event.target.name === "mode") switchMode(event.target.value);
  else onWhyChange();
}

// The text goes to the clipboard if the browser allows it. If it does not, the same text is laid
// out ready to copy by hand, so the press never fails without saying so.
async function copyResult(button) {
  const text = resultText(state.results, { date: state.mode === "daily" ? state.dailyDate : null, url: SITE_URL });
  const copied = await copyText(text);
  if (!button.isConnected) return;
  const status = byId("copy-status");
  window.clearTimeout(state.copiedTimer);
  byId("copy-fallback").hidden = copied;
  if (copied) {
    button.textContent = "Copied";
    status.textContent = "Copied";
    state.copiedTimer = window.setTimeout(() => {
      button.textContent = "Copy result";
      status.textContent = "";
    }, COPIED_MS);
    return;
  }
  button.textContent = "Copy result";
  status.textContent = COPY_FAILED;
  const field = byId("copy-text");
  field.value = text;
  field.rows = text.split("\n").length;
  // Rows hold only lines that do not wrap, so without field-sizing the height is set to fit.
  if (!CSS.supports("field-sizing", "content")) {
    field.style.height = "";
    field.style.height = `${field.scrollHeight + field.offsetHeight - field.clientHeight}px`;
  }
  field.focus();
  field.setSelectionRange(0, text.length);
}

function onRailClick(event) {
  const past = event.target.closest("button.past");
  if (!past) return;
  const round = currentRound();
  openDetails(
    round.history.map((article) => ({ article, round, kind: "past" })),
    Number(past.dataset.past),
  );
}

function outcomeText(hit) {
  return hit ? "Picked it" : "Picked another piece";
}

function longestRun() {
  let run = 0;
  return state.results.reduce((best, { you }) => {
    run = you ? run + 1 : 0;
    return Math.max(best, run);
  }, 0);
}

function renderBagPage() {
  const total = state.deal.length;
  const you = countOf("you");
  const recommender = countOf("recommender");
  const run = longestRun();
  let result = "Level";
  if (you > recommender) result = `You by ${you - recommender}`;
  else if (recommender > you) result = `AI by ${recommender - you}`;
  const rows = state.results
    .map(({ round, ...outcome }, i) => {
      const article = boughtCard(round);
      const facts = [
        ["Art. no.", article.article_id],
        ["Colour", colourLine(article)],
        ["Bought by", shopperName(round)],
        ["You", outcomeText(outcome.you)],
        ["AI", outcomeText(outcome.recommender)],
      ];
      return `
        <li class="bag-item">
          <button type="button" class="photo" data-action="review" data-result="${i}" aria-haspopup="dialog" aria-label="Details: ${esc(productTitle(article))}">${garment(article)}</button>
          <div>
            <h2>${esc(productTitle(article))}</h2>
            <p class="strong">${esc(priceLabel(article))}</p>
          </div>
          <dl>${facts.map(([term, detail]) => `<div><dt>${term}</dt><dd>${esc(detail)}</dd></div>`).join("")}</dl>
        </li>`;
    })
    .join("");
  const score = (term, hits) => `<div><dt>${term}</dt><dd>${hits} of ${total}</dd></div>`;
  const onward =
    state.mode === "daily"
      ? '<button type="button" class="button" data-action="free-play">Switch to Free play</button>'
      : `<button type="button" class="button" data-action="new-deal">Next ${total} shoppers</button>`;
  state.choice = null;
  resetWhy();
  dom.rail.hidden = true;
  dom.play.classList.add("is-bag");
  dom.stage.innerHTML = `
    <div class="bag-page">
      <div>
        <div class="bag-head">
          <h1 tabindex="-1">Your bag</h1>
          ${modesMarkup()}
        </div>
        <p class="muted">${bagTotal()}</p>
        <ol class="bag-items">${rows}</ol>
      </div>
      <aside class="summary" aria-labelledby="summary-title">
        <h2 id="summary-title">Summary</h2>
        <dl>
          ${score("You", you)}
          ${score("AI", recommender)}
          ${score("Best sellers", countOf("popular"))}
          ${run >= 2 ? `<div><dt>Longest run</dt><dd>${run} in a row</dd></div>` : ""}
          <div class="summary-result"><dt>Result</dt><dd>${result}</dd></div>
        </dl>
        <div class="summary-actions">
          <button type="button" class="button button-secondary" data-action="copy-result">Copy result</button>
          <p class="visually-hidden" id="copy-status" role="status"></p>
          <div class="copy-fallback" id="copy-fallback" hidden>
            <p>${COPY_FAILED}</p>
            <textarea id="copy-text" readonly spellcheck="false" aria-label="Your result"></textarea>
          </div>
          ${onward}
        </div>
      </aside>
    </div>`;
  updateCounts();
  dom.stage.querySelector("h1").focus({ preventScroll: true });
}

function renderMessage(title, body, withRetry) {
  dom.rail.hidden = true;
  dom.play.classList.add("is-bag");
  dom.stage.innerHTML = `
    <div class="message">
      <h1 class="question">${title}</h1>
      ${body}
      ${withRetry ? '<button type="button" class="button" data-action="retry">Try again</button>' : ""}
    </div>`;
}

function renderLoadError(error) {
  const fromDisk = window.location.protocol === "file:";
  const body = fromDisk
    ? `<p class="muted">Browsers do not let a page opened from disk read <code>game_data.json</code>. Serve the folder instead, then open <code>localhost:8080</code>.</p>
       <pre><code>python -m http.server 8080 --directory docs</code></pre>`
    : `<p class="muted"><code>game_data.json</code> did not load (${esc(error.message)}). To rebuild it, run <code>make export-game</code>.</p>`;
  renderMessage("We could not load the shoppers", body, !fromDisk);
}

function renderLoading() {
  dom.play.classList.remove("is-bag");
  dom.rail.hidden = false;
  dom.rail.innerHTML = "";
  dom.stage.innerHTML = `
    <div class="toolbar"><p class="muted" role="status">Loading</p></div>
    <div class="board is-loading" aria-hidden="true">
      <ol class="wall">${'<li class="product"><div class="card"><div class="photo"></div></div></li>'.repeat(4)}</ol>
    </div>`;
}

function selectTab(tab) {
  settleReveal();
  dom.tabs.forEach((other) => {
    const selected = other === tab;
    other.setAttribute("aria-selected", String(selected));
    other.tabIndex = selected ? 0 : -1;
    byId(other.getAttribute("aria-controls")).hidden = !selected;
  });
  syncHash();
  window.scrollTo(0, 0);
  if (!dom.play.hidden) refreshDaily();
  offerDemo();
}

// The hash names what is on screen: The model, today's Daily 8 or Free play. Until the game has
// loaded, Play keeps whichever mode the link asked for.
function syncHash() {
  let hash = "#play";
  if (dom.play.hidden) hash = "#model";
  else if (state.mode === "daily" || dailyLinked) hash = "#daily";
  if (window.location.hash !== hash) window.history.replaceState(null, "", hash);
}

// A hash typed or followed after load moves to that view. Any other hash, such as the skip
// link's, is left alone, and an open dialog keeps the game under it as it is.
function followHash() {
  const hash = viewHash();
  if (!["#model", "#daily", "#play"].includes(hash)) return;
  if (document.querySelector("dialog[open]")) {
    syncHash();
    return;
  }
  if (hash === "#model") {
    selectTab(dom.tabs[1]);
    return;
  }
  const mode = hash === "#daily" ? "daily" : "free";
  if (!state.deal.length) {
    dailyLinked = mode === "daily";
    selectTab(dom.tabs[0]);
    return;
  }
  // Play is shown before the switch so the switch can measure and focus, and a demo still to
  // come waits until the board under it is the one asked for.
  if (dom.play.hidden) {
    const { demoDue } = state;
    state.demoDue = false;
    selectTab(dom.tabs[0]);
    state.demoDue = demoDue;
  }
  switchMode(mode);
  syncHash();
  offerDemo();
}

function wireTabs() {
  dom.tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      const last = dom.tabs.length - 1;
      const targets = { ArrowRight: index === last ? 0 : index + 1, ArrowLeft: index === 0 ? last : index - 1, Home: 0, End: last };
      if (!(event.key in targets)) return;
      event.preventDefault();
      selectTab(dom.tabs[targets[event.key]]);
      dom.tabs[targets[event.key]].focus();
    });
  });
  document.addEventListener("click", (event) => {
    const link = event.target.closest("[data-view]");
    if (!link) return;
    event.preventDefault();
    selectTab(byId(link.dataset.view));
    const target = byId(link.dataset.target);
    if (!target) return;
    if (target instanceof HTMLDetailsElement) target.open = true;
    target.scrollIntoView();
    (target.querySelector("summary") || target).focus({ preventScroll: true });
  });
  selectTab(viewHash() === "#model" ? dom.tabs[1] : dom.tabs[0]);
  window.addEventListener("hashchange", followHash);
}

function onKeydown(event) {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
  const target = event.target instanceof Element ? event.target : document.body;
  const typing = target.closest('textarea, select, input:not([type="checkbox"], [type="radio"])');
  if (typing) return;
  // A held key must not pick a piece, confirm it and move on in one press.
  if (event.repeat && (/^(?:[1-4]|Enter)$/.test(event.key) || (event.key === " " && target.closest("button")))) {
    event.preventDefault();
    return;
  }
  if (dom.demo.open) {
    onDemoKeydown(event, target);
    return;
  }
  if (document.querySelector("dialog[open]")) return;
  if (dom.play.hidden || !dom.stage.querySelector(".card-pick")) return;
  const isEnter = event.key === "Enter";
  const isFree = !target.closest(OWN_ENTER);
  if (isFree && (isEnter || event.key === " ") && (state.reveal || hasJustLanded())) {
    event.preventDefault();
    settleReveal();
  } else if (event.key === "Escape" && state.whyOpen) {
    setWhyOpen(false);
    dom.stage.querySelector('[data-action="why"]').focus({ preventScroll: true });
  } else if (/^[1-4]$/.test(event.key) && state.choice === null) {
    event.preventDefault();
    choose(Number(event.key) - 1, { fromKeyboard: true });
  } else if (isFree && isEnter && state.choice !== null) {
    event.preventDefault();
    next();
  }
}

async function load() {
  renderLoading();
  const started = performance.now();
  try {
    const [dataResponse, manifestResponse, hdManifestResponse] = await Promise.all([
      fetch(DATA_URL, { cache: "no-cache" }),
      fetch(PHOTO_MANIFEST_URL, { cache: "no-cache" }).catch(() => null),
      fetch(HD_MANIFEST_URL, { cache: "no-cache" }).catch(() => null),
    ]);
    if (!dataResponse.ok) throw new Error(`HTTP ${dataResponse.status}`);
    state.data = await dataResponse.json();
    if (performance.now() - started > SLOW_DATA_MS) state.slowNet = true;
    const photos = manifestResponse && manifestResponse.ok ? await manifestResponse.json().catch(() => []) : [];
    const hdPhotos = hdManifestResponse && hdManifestResponse.ok ? await hdManifestResponse.json().catch(() => []) : [];
    state.photos = new Set(Array.isArray(photos) ? photos : []);
    state.hdPhotos = new Set(Array.isArray(hdPhotos) ? hdPhotos : []);
  } catch (error) {
    renderLoadError(error);
    return;
  }
  state.rounds = (state.data.rounds || []).filter((round) => round.candidates.length === 4 && boughtCard(round));
  // The demo's pieces and The model's examples come with the rounds but are not dealt in them.
  const articles = [...(state.data.extra_articles || []), ...state.rounds.flatMap((round) => [...round.history, ...round.candidates])];
  articles.forEach((article) => state.articles.set(article.article_id, article));
  indexRounds();
  renderResults();
  renderShopperNotes();
  renderExamples();
  renderLegend();
  if (!state.rounds.length) {
    renderMessage("There are no shoppers to show yet", '<p class="muted">Build them with <code>make export-game</code>.</p>', false);
    return;
  }
  const saved = readProgress(state.rounds.length);
  state.order = saved ? saved.order : openingOrder();
  state.cursor = saved ? Math.min(saved.cursor, state.order.length) : 0;
  // Nothing saved is restored until the demo has been seen, so a first visit opens on Free play,
  // or on today's Daily 8 when the link asked for it.
  state.firstShopper = !hasSeenOnboarding();
  if (dailyLinked) state.mode = "daily";
  else state.mode = state.firstShopper ? "free" : readMode();
  dailyLinked = false;
  showDeal(state.firstShopper ? null : unparkDeal(state.mode));
  syncHash();
  state.demoDue = state.firstShopper && canDemo();
  offerDemo();
}

wireNetworkHint();
wireTabs();
wireDrawers({ choose, startDeal, selectTab, switchMode });
wireDemo();
wireApi();
dom.rail.addEventListener("click", onRailClick);
dom.stage.addEventListener("click", onStageClick);
dom.stage.addEventListener("change", onStageChange);
["pointerdown", "focusin"].forEach((type) => {
  dom.stage.addEventListener(type, (event) => {
    if (event.target.closest("#why")) cancelAutoSort();
  });
});
document.addEventListener("keydown", onKeydown);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !dom.play.hidden) refreshDaily();
});
document.addEventListener("error", onPhotoError, true);
load();
