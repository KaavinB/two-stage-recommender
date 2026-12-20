// The Quick Demo sheet a first visit opens on.

import { byId, cancelAutoSort, DEMO, DEMO_IDS, dom, markOnboarded, productAt, state, TAGS } from "./state.js";
import { esc, garment, priceLabel, watchHdPhotos } from "./format.js";
import { cancelReveal, DEMO_GAPS_MS, hasJustLanded, revealTags, settleReveal } from "./reveal.js";

export function canDemo() {
  return DEMO_IDS.every((id) => state.articles.has(id) && state.photos.has(id));
}

function demoPieceMarkup({ id, title }, index) {
  const article = state.articles.get(id);
  const price = priceLabel(article);
  return `
    <li class="product" data-index="${index}">
      <div class="card">
        <div class="photo">${garment(article, { hd: true })}</div>
        <span class="pick-bar" aria-hidden="true">Pick this one</span>
        <p class="labels" aria-hidden="true"></p>
        <button type="button" class="card-pick" aria-label="Pick piece ${index + 1} of ${DEMO.pieces.length}: ${esc(title)}, ${esc(price)}">
          <span class="card-title">${esc(title)}</span>
          <span class="card-price">${esc(price)}</span>
        </button>
      </div>
    </li>`;
}

function renderDemo() {
  state.demoChoice = null;
  byId("demo-history").innerHTML = DEMO.history
    .map(
      ({ id, title, note }) => `
      <li>
        <span class="photo">${garment(state.articles.get(id))}</span>
        <span><span class="past-title">${esc(title)}</span><span class="past-colour">${esc(note)}</span></span>
      </li>`,
    )
    .join("");
  dom.demoWall.classList.remove("is-picking", "is-revealed");
  dom.demoWall.innerHTML = DEMO.pieces.map(demoPieceMarkup).join("");
  dom.demoKey.innerHTML = DEMO.key
    .map(({ tag, meaning }) => `<div data-tag="${tag}"><dt>${TAGS[tag]}</dt><dd>${esc(meaning)}</dd><dd class="demo-answer"></dd></div>`)
    .join("");
  dom.demoVerdict.textContent = "";
  dom.demoSkip.hidden = false;
  dom.demoStart.hidden = true;
  dom.demoStart.textContent = state.results.length ? "Back to the game" : "Start playing";
  watchHdPhotos(dom.demoWall);
}

// The sheet opens over whatever the game is showing and leaves it untouched. A visitor who
// arrives on The model is left to read, and meets the demo when they first come to play.
export function offerDemo() {
  if (!state.demoDue || dom.play.hidden || document.querySelector("dialog[open]")) return;
  state.demoDue = false;
  settleReveal();
  cancelAutoSort();
  renderDemo();
  dom.demo.showModal();
  dom.demo.scrollTop = 0;
}

// Each tag also fills in its row of the key as it lands, one colour at a time.
function chooseDemo(index, fromKeyboard = false) {
  if (state.demoChoice !== null) return;
  state.demoChoice = index;
  if (document.activeElement === dom.demoSkip) byId("demo-title").focus({ preventScroll: true });
  dom.demoSkip.hidden = true;
  dom.demoWall.querySelectorAll(".card-pick").forEach((button) => button.setAttribute("aria-disabled", "true"));
  const places = {
    you: index,
    ai: DEMO.pieces.findIndex((piece) => piece.isAiPick),
    bought: DEMO.pieces.findIndex((piece) => piece.isBought),
  };
  revealTags(dom.demoWall, places, DEMO_GAPS_MS, (tag, place) => {
    const row = dom.demoKey.querySelector(`[data-tag="${tag}"]`);
    row.classList.add("is-known");
    row.querySelector(".demo-answer").textContent = DEMO.pieces[place].title;
    if (tag === "bought") finishDemo(index, fromKeyboard);
  });
}

function finishDemo(index, fromKeyboard) {
  dom.demoVerdict.textContent = DEMO.pieces[index].verdict;
  dom.demoStart.hidden = false;
  dom.demoStart.scrollIntoView({ block: "nearest" });
  if (fromKeyboard) dom.demoStart.focus({ preventScroll: true });
  DEMO.pieces.forEach((piece, i) => {
    const facts = [piece.title, piece.isBought && "bought", i === index && "your pick", piece.isAiPick && "AI pick"];
    productAt(i, dom.demoWall).querySelector(".card-pick").setAttribute("aria-label", facts.filter(Boolean).join(", "));
  });
}

function onDemoClick(event) {
  // The sheet can still be clicked while it slides away, and by then the game is back in play.
  if (!dom.demo.open) return;
  const product = event.target.closest(".product");
  if (product && event.detail > 1) return;
  if (state.reveal) settleReveal();
  else if (hasJustLanded()) return;
  else if (product) chooseDemo(Number(product.dataset.index), event.detail === 0);
  else if (event.target === dom.demo || event.target.closest("[data-close]")) dom.demo.close();
}

export function onDemoKeydown(event, target) {
  const isEnter = event.key === "Enter";
  if (/^[1-3]$/.test(event.key)) {
    event.preventDefault();
    chooseDemo(Number(event.key) - 1, true);
  } else if ((isEnter || event.key === " ") && (state.reveal || hasJustLanded())) {
    event.preventDefault();
    settleReveal();
  } else if (isEnter && state.demoChoice !== null && !target.closest("[data-close]")) {
    event.preventDefault();
    dom.demo.close();
  }
}

function onDemoClose() {
  cancelReveal();
  markOnboarded();
  dom.stage.querySelector("h1").focus({ preventScroll: true });
}

export function wireDemo() {
  dom.demo.addEventListener("click", onDemoClick);
  dom.demo.addEventListener("close", onDemoClose);
}
