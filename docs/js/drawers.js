// The Details, Bag and Help drawers.

import { boughtCard, byId, currentRound, dealFinished, dom, state } from "./state.js";
import {
  bagTotal,
  colourLine,
  esc,
  garment,
  labelsFor,
  ordinal,
  priceLabel,
  productTitle,
  shopperName,
  sourcesMarkup,
  wardrobeNote,
  watchHdPhotos,
} from "./format.js";
import { settleReveal } from "./reveal.js";
import { canDemo, offerDemo } from "./demo.js";

// Picking a piece, dealing, switching tabs and switching modes belong to app.js, which imports
// this module, so app.js hands them over in wireDrawers.
const game = { choose: null, startDeal: null, selectTab: null, switchMode: null };

export function openChoiceDetails(index) {
  const round = currentRound();
  const order = Array.from(dom.stage.querySelectorAll(".product"), (product) => Number(product.dataset.index));
  openDetails(
    order.map((i) => ({ article: round.candidates[i], round, kind: "choice", index: i })),
    order.indexOf(index),
  );
}

export function openBagDetails(position) {
  openDetails(
    state.results.map(({ round }) => ({ article: boughtCard(round), round, kind: "choice", index: round.candidates.indexOf(boughtCard(round)) })),
    position,
  );
}

export function openDetails(items, position) {
  settleReveal();
  state.detail = { items, position };
  renderDetails();
  dom.detail.showModal();
  byId("detail-title").focus({ preventScroll: true });
}

function stepDetails(step) {
  const { items, position } = state.detail;
  state.detail.position = (position + step + items.length) % items.length;
  renderDetails();
}

function renderDetails() {
  const { items, position } = state.detail;
  const { article, round, kind, index } = items[position];
  const isChoice = kind === "choice";
  const result = isChoice && state.results.find((entry) => entry.round === round);
  const rows = [
    ["Department", esc(article.department_name)],
    ["Section", esc(article.index_group_name)],
    ["Pattern", esc(article.graphical_appearance_name)],
    ["Art. no.", esc(article.article_id)],
    isChoice && ["In their wardrobe", esc(wardrobeNote(article, round))],
    result && ["Ranked", `${ordinal(article.xgb_rank_in_round)} of 4, ${ordinal(article.xgb_rank_overall)} of ${round.pool_size} overall`],
    result && ["Found in", sourcesMarkup(article)],
  ];
  byId("detail-count").textContent = `${isChoice ? "Piece" : "Past purchase"} ${position + 1} of ${items.length}`;
  byId("detail-title").textContent = productTitle(article);
  byId("detail-price").textContent = priceLabel(article);
  byId("detail-price").classList.toggle("is-bought-price", Boolean(result) && article.is_purchased);
  byId("detail-colour").textContent = colourLine(article);
  byId("detail-photo").innerHTML = `<div class="photo">${garment(article, { hd: true })}</div>${result ? `<p class="labels">${labelsFor(article, index === result.choice)}</p>` : ""}`;
  watchHdPhotos(byId("detail-photo"));
  byId("detail-facts").innerHTML = `
    <p>${esc(article.detail_desc || "No description available")}</p>
    <dl class="facts">
      ${rows
        .filter((row) => row && row[1])
        .map(([term, detail]) => `<div><dt>${term}</dt><dd>${detail}</dd></div>`)
        .join("")}
    </dl>`;
  byId("detail-foot").hidden = !isChoice || Boolean(result);
  byId("detail-body").scrollTop = 0;
}

function onDetailClick(event) {
  const name = event.target.closest("[data-detail]")?.dataset.detail;
  if (name === "previous") stepDetails(-1);
  else if (name === "next") stepDetails(1);
  else if (name === "pick") {
    const { items, position } = state.detail;
    dom.detail.close();
    game.choose(items[position].index, { fromKeyboard: event.detail === 0, fromDrawer: true });
  }
}

function onDetailKeydown(event) {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  stepDetails(event.key === "ArrowLeft" ? -1 : 1);
}

function whoGotIt({ you, recommender }) {
  if (you && recommender) return "You and the AI picked it";
  if (you) return "You picked it";
  if (recommender) return "The AI picked it";
  return "Neither of you picked it";
}

function openBag() {
  settleReveal();
  renderBagDrawer();
  dom.bag.showModal();
  byId("bag-title").focus({ preventScroll: true });
}

function renderBagDrawer() {
  const rows = state.results
    .map(({ round, ...result }) => {
      const article = boughtCard(round);
      return `
        <li>
          <div class="photo">${garment(article)}</div>
          <div>
            <p>${esc(productTitle(article))}</p>
            <p class="strong">${esc(priceLabel(article))}</p>
            <p class="muted">Art. no. ${esc(article.article_id)}</p>
            <p class="muted">${esc(shopperName(round))}. ${whoGotIt(result)}.</p>
          </div>
        </li>`;
    })
    .join("");
  byId("bag-body").innerHTML = rows ? `<p class="muted">${bagTotal()}</p><ol class="bag-lines">${rows}</ol>` : "<p>Your bag is empty.</p>";
  renderBagActions(false);
}

// Today's Daily 8 is the same for everyone and cannot be dealt again, so from it the way on is
// Free play, which keeps its own bag.
function renderBagActions(confirming) {
  const foot = byId("bag-foot");
  const view = dealFinished() ? '<button type="button" class="button" data-bag="view">View full bag</button>' : "";
  foot.hidden = !state.deal.length || state.demoDue;
  if (state.mode === "daily") {
    foot.innerHTML = `${view}<button type="button" class="link" data-bag="free">Switch to Free play</button>`;
    return;
  }
  foot.innerHTML = confirming
    ? `<p>This empties your bag and starts with 8 new shoppers.</p>
       <div class="button-pair">
         <button type="button" class="button button-secondary" data-bag="keep">Keep playing</button>
         <button type="button" class="button" data-bag="restart">Start again</button>
       </div>`
    : `${view}
       <button type="button" class="link" data-bag="ask">Start again with ${state.deal.length} new shoppers</button>`;
}

function onBagClick(event) {
  const name = event.target.closest("[data-bag]")?.dataset.bag;
  if (!name) return;
  if (name === "ask" && state.results.length) {
    renderBagActions(true);
    dom.bag.querySelector('[data-bag="keep"]').focus();
  } else if (name === "keep") {
    renderBagActions(false);
    dom.bag.querySelector('[data-bag="ask"]').focus();
  } else {
    dom.bag.close();
    game.selectTab(dom.tabs[0]);
    if (name === "free") game.switchMode("free");
    else if (name !== "view") game.startDeal();
    dom.stage.querySelector("h1").focus({ preventScroll: true });
  }
}

export function renderLegend() {
  dom.help.querySelectorAll("[data-article]").forEach((photo) => {
    const article = state.articles.get(photo.dataset.article);
    if (article) photo.innerHTML = garment(article, { loading: "lazy" });
  });
  dom.helpReplay.hidden = !canDemo();
}

function openHelp() {
  settleReveal();
  dom.help.showModal();
}

export function wireDrawers(hooks) {
  Object.assign(game, hooks);
  [dom.detail, dom.bag, dom.help].forEach((drawer) => {
    drawer.addEventListener("click", (event) => {
      if (event.target === drawer || event.target.closest("[data-close]")) drawer.close();
    });
    drawer.addEventListener("close", offerDemo);
  });
  document.querySelectorAll('[data-open="help"]').forEach((trigger) => trigger.addEventListener("click", openHelp));
  document.querySelectorAll('[data-open="bag"]').forEach((trigger) => trigger.addEventListener("click", openBag));
  dom.detail.addEventListener("click", onDetailClick);
  dom.detail.addEventListener("keydown", onDetailKeydown);
  dom.bag.addEventListener("click", onBagClick);
  dom.helpStart.addEventListener("click", () => {
    dom.help.close();
    game.selectTab(dom.tabs[0]);
  });
  dom.helpReplay.addEventListener("click", () => {
    dom.help.close();
    state.demoDue = true;
    if (dom.play.hidden) game.selectTab(dom.tabs[0]);
    else offerDemo();
  });
}
