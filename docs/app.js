/*
  Next Week's Bag: the game, the model notes and the live API explorer.

  Works the same on GitHub Pages and behind FastAPI: every request is relative to the page,
  and the API explorer only appears when GET health answers like the recommender does.
*/
(function () {
  "use strict";

  const DEAL_SIZE = 8;
  const DATA_URL = "game_data.json";
  const PHOTO_MANIFEST_URL = "images/manifest.json";
  const PROGRESS_KEY = "nwb-progress-v1";
  const ONBOARD_KEY = "nwb-onboarded-v1";
  const API_TIMEOUT_MS = 2500;
  const SOURCES = [
    { key: "two_tower", label: "Two-Tower" },
    { key: "copurchase", label: "Co-Purchase" },
    { key: "repeat", label: "Repeat" },
    { key: "popular", label: "Popular" },
  ];
  const SOURCE_LABEL = Object.fromEntries(SOURCES.map((source) => [source.key, source.label]));
  const STEP_LABELS = {
    lookup_history: "Look up history",
    user_tower: "User tower",
    faiss_search: "FAISS search",
    blend_candidates: "Blend candidates",
    build_features: "Build 26 features",
    rank_and_sort: "XGBoost rank",
  };

  const number = new Intl.NumberFormat("en-US");
  const garments = window.NWBGarments;

  const state = {
    data: null,
    rounds: [],
    order: [],
    cursor: 0,
    deal: [],
    position: 0,
    results: [],
    choice: null,
    streak: 0,
    bestStreak: 0,
    dealNumber: 0,
    sourcesOn: new Set(SOURCES.map((source) => source.key)),
    articles: new Map(),
    photos: new Set(),
    nextUid: 0,
  };

  const dom = {
    tabs: Array.from(document.querySelectorAll('[role="tab"]')),
    scoreboard: document.getElementById("scoreboard"),
    scoreYou: document.getElementById("score-you"),
    scoreAi: document.getElementById("score-ai"),
    dossier: document.getElementById("dossier"),
    stage: document.getElementById("stage"),
    intro: document.getElementById("intro-sheet"),
    introStart: document.getElementById("intro-start"),
    openRules: document.getElementById("open-rules"),
  };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  }

  function uid() {
    state.nextUid += 1;
    return state.nextUid;
  }

  function garment(article, kind = "thumb") {
    if (article && article.article_id && state.photos.has(article.article_id)) {
      const loading = kind === "api" ? "lazy" : "eager";
      return `<img class="garment-photo" src="images/${esc(article.article_id)}.webp" alt="" data-article-id="${esc(article.article_id)}" loading="${loading}" decoding="async">`;
    }
    return garments ? garments.render(article, uid()) : "";
  }

  function preloadNextRoundPhotos() {
    const nextIdx = state.deal[state.position + 1];
    if (nextIdx == null) return;
    const nextRound = state.rounds[nextIdx];
    if (!nextRound) return;
    [...nextRound.history, ...nextRound.candidates].forEach((item) => {
      if (state.photos.has(item.article_id)) {
        const img = new Image();
        img.src = `images/${item.article_id}.webp`;
      }
    });
  }

  function swatch(article) {
    const hex = garments ? garments.colourHex(article.colour_group_name) : "#A7A49C";
    return `<span class="swatch" style="--swatch:${hex}" aria-hidden="true"></span>`;
  }

  function colourName(article) {
    return article.colour_group_name || "Colour not listed";
  }

  function itemSubtitle(article) {
    const colour = colourName(article);
    const type = (article.product_type_name || "").trim();
    if (!type || type.toLowerCase() === "unknown") return colour;
    const nameLower = (article.prod_name || "").toLowerCase();
    const typeLower = type.toLowerCase();
    const tokens = typeLower.split(/[\s/]+/).filter((t) => t.length >= 3);
    const alreadyNamed = tokens.some((token) => {
      const stem = token.endsWith("s") && token.length > 3 ? token.slice(0, -1) : token;
      return nameLower.includes(stem);
    });
    if (alreadyNamed) return colour;
    if (typeLower === "trousers" && nameLower.includes("tregging")) return colour;
    if (typeLower === "leggings/tights" && nameLower.includes("denim")) return `${colour} jeggings`;
    return `${colour} ${typeLower}`;
  }

  function shuffle(values) {
    const copy = values.slice();
    for (let i = copy.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  function range(n) {
    return Array.from({ length: n }, (_, i) => i);
  }

  function readProgress(total) {
    try {
      const saved = JSON.parse(window.localStorage.getItem(PROGRESS_KEY) || "null");
      const valid =
        saved &&
        Array.isArray(saved.order) &&
        saved.total === total &&
        saved.order.length > 0 &&
        saved.order.every((i) => Number.isInteger(i) && i >= 0 && i < total);
      return valid ? saved : null;
    } catch (error) {
      return null;
    }
  }

  function saveProgress() {
    try {
      window.localStorage.setItem(
        PROGRESS_KEY,
        JSON.stringify({ total: state.rounds.length, order: state.order, cursor: state.cursor, dealNumber: state.dealNumber }),
      );
    } catch (error) {
      /* Private windows may refuse storage; the game simply forgets which rounds were seen. */
    }
  }

  // Deals walk through a shuffled order of every round, so a player sees each shopper once
  // before any comes back.
  function drawDeal() {
    const total = state.rounds.length;
    const size = Math.min(DEAL_SIZE, total);
    const deal = state.order.slice(state.cursor, state.cursor + size);
    state.cursor += deal.length;
    if (deal.length < size) {
      state.order = shuffle(range(total).filter((i) => !deal.includes(i)));
      state.cursor = size - deal.length;
      deal.push(...state.order.slice(0, state.cursor));
    }
    state.dealNumber += 1;
    saveProgress();
    return deal;
  }

  function startDeal() {
    state.deal = drawDeal();
    state.position = 0;
    state.results = [];
    state.streak = 0;
    state.bestStreak = 0;
    renderRound();
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }

  function currentRound() {
    return state.rounds[state.deal[state.position]];
  }

  function purchasedCard(round) {
    return round.candidates.find((card) => card.is_purchased);
  }

  function pickedBy(round, field) {
    return round.candidates.find((card) => card[field] === 1);
  }

  function ordinal(n) {
    const tens = n % 100;
    const suffix = tens >= 11 && tens <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";
    return `${n}${suffix}`;
  }

  // The strongest plain-language reason, from the signals the ranker saw.
  function reason(card) {
    const s = card.signals;
    const type = card.product_type_name ? card.product_type_name.toLowerCase() : "piece";
    if (s.ci_buy_cnt > 0) return `They had bought this exact piece ${s.ci_buy_cnt === 1 ? "once" : `${s.ci_buy_cnt} times`} before.`;
    if (s.ci_same_product_code_cnt > 0) return "They already owned this style in another colour.";
    if (s.co_rank) return `Often bought alongside pieces in their history (#${s.co_rank} match).`;
    if (s.ci_same_product_type_cnt > 1) return `They already bought ${s.ci_same_product_type_cnt} similar ${type} pieces.`;
    if (s.tt_rank) return `Close match to their past style (#${s.tt_rank} of 100 taste picks).`;
    if (card.pop_rank_overall) return `It was the ${ordinal(card.pop_rank_overall)} best seller the week before.`;
    return "Nothing in their history pointed at it.";
  }

  function selectTab(tab, moveFocus) {
    dom.tabs.forEach((other) => {
      const selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      other.tabIndex = selected ? 0 : -1;
      document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
    });
    if (moveFocus) tab.focus();
    if (tab.id === "tab-model") checkApi();
    const hash = tab.id === "tab-model" ? "#model" : "#play";
    if (window.location.hash !== hash) window.history.replaceState(null, "", hash);
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }

  function wireTabs() {
    dom.tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => selectTab(tab, false));
      tab.addEventListener("keydown", (event) => {
        const last = dom.tabs.length - 1;
        const targets = { ArrowRight: index === last ? 0 : index + 1, ArrowLeft: index === 0 ? last : index - 1, Home: 0, End: last };
        if (event.key in targets) {
          event.preventDefault();
          selectTab(dom.tabs[targets[event.key]], true);
        }
      });
    });
    const start = window.location.hash === "#model" ? dom.tabs[1] : dom.tabs[0];
    selectTab(start, false);
  }

  function updateScoreboard() {
    const total = (key) => state.results.filter((result) => result[key]).length;
    dom.scoreYou.textContent = total("you");
    dom.scoreAi.textContent = total("ai");
  }

  function shopperSummary(shopper) {
    const parts = [];
    if (shopper.age_label && shopper.age_label !== "Age unspecified") {
      parts.push(`Age ${shopper.age_label}`);
    }
    if (shopper.online_share_pct != null) {
      if (shopper.online_share_pct >= 75) parts.push("buys mostly online");
      else if (shopper.online_share_pct <= 25) parts.push("shops mostly in store");
      else parts.push("shops online and in store");
    }
    if (!parts.length) return "Real H&M shopper from Sept 2020.";
    const joined = parts.join(", ");
    return `${joined.charAt(0).toUpperCase()}${joined.slice(1)}.`;
  }

  function progressMarkup(showRedeal = true) {
    const segments = state.deal
      .map((_, i) => {
        const result = state.results[i];
        const status = result ? (result.you ? "hit" : "miss") : i === state.position ? "now" : "todo";
        return `<span class="segment segment-${status}"></span>`;
      })
      .join("");
    const hits = state.results.filter((result) => result.you).length;
    const label = `Round ${Math.min(state.position + 1, state.deal.length)} of ${state.deal.length}: ${hits} right, ${state.results.length - hits} wrong so far`;
    return `
      <div class="progress">
        <div class="progress-strip" role="img" aria-label="${esc(label)}">${segments}</div>
        <p class="progress-line"><span>${showRedeal ? `Streak <span class="mono">${state.streak}</span>` : `Best streak <span class="mono">${state.bestStreak}</span>`}</span>${showRedeal ? '<button type="button" class="text-button" data-action="redeal">New deal</button>' : ""}</p>
      </div>`;
  }

  function renderDossier(round) {
    const shopper = round.shopper;
    const history = round.history
      .map(
        (item, i) => `
        <li>
          <button type="button" class="history-item" aria-expanded="false" aria-controls="history-${i}">
            <span class="thumb">${garment(item)}</span>
            <span class="history-text">
              <span class="history-name">${esc(item.prod_name)}</span>
              <span class="history-meta">${swatch(item)}${esc(itemSubtitle(item))}</span>
            </span>
          </button>
          <div class="history-desc" id="history-${i}" hidden>
            <p>${esc(item.detail_desc || "No description in the catalogue.")}</p>
            <p class="small muted">${esc(item.department_name)}${item.price_display ? `, ${esc(item.price_display)}` : ""}</p>
          </div>
        </li>`,
      )
      .join("");
    dom.dossier.innerHTML = `
      <p class="dossier-kicker">Round ${Math.min(state.position + 1, state.deal.length)} of ${state.deal.length}</p>
      <h2 class="shopper-id">${esc(shopper.label)}</h2>
      <p class="shopper-summary">${esc(shopperSummary(shopper))}</p>
      <h3 class="history-title">Recently bought</h3>
      <ul class="history">${history}</ul>
      ${progressMarkup()}`;
  }

  function onDossierClick(event) {
    const item = event.target.closest(".history-item");
    if (item) {
      const open = item.getAttribute("aria-expanded") === "true";
      dom.dossier.querySelectorAll('.history-item[aria-expanded="true"]').forEach((other) => {
        if (other !== item) {
          other.setAttribute("aria-expanded", "false");
          document.getElementById(other.getAttribute("aria-controls")).hidden = true;
        }
      });
      item.setAttribute("aria-expanded", String(!open));
      document.getElementById(item.getAttribute("aria-controls")).hidden = open;
      return;
    }
    if (event.target.closest('[data-action="redeal"]')) startDeal();
  }

  function plateMarkup(card, index) {
    const label = `Pick ${index + 1}: ${card.prod_name}, ${colourName(card)}${card.price_display ? `, ${card.price_display}` : ""}`;
    return `
      <li>
        <button type="button" class="plate" data-index="${index}" aria-label="${esc(label)}">
          <span class="plate-canvas"><span class="plate-index mono" aria-hidden="true">${index + 1}</span>${garment(card, "plate")}<span class="plate-tags"></span></span>
          <span class="plate-caption">
            <span class="plate-head">
              <span class="plate-name">${esc(card.prod_name)}</span>
              <span class="plate-price mono">${esc(card.price_display || "")}</span>
            </span>
            <span class="plate-meta">${swatch(card)}${esc(itemSubtitle(card))}</span>
          </span>
        </button>
      </li>`;
  }

  function renderRound() {
    const round = currentRound();
    state.choice = null;
    renderDossier(round);
    dom.stage.innerHTML = `
      <div class="stage-head">
        <h1 class="question" tabindex="-1">Which one did they buy next?</h1>
      </div>
      <ol class="rack">${round.candidates.map(plateMarkup).join("")}</ol>
      <div class="verdict" aria-live="polite"></div>
      <section class="xray" id="xray-panel" aria-labelledby="xray-title" hidden></section>`;
    updateScoreboard();
    preloadNextRoundPhotos();
  }

  function verdictMarkup(round, choice) {
    const bought = purchasedCard(round);
    const ai = pickedBy(round, "xgb_rank_in_round");
    const you = round.candidates[choice] === bought;
    const aiRight = ai === bought;
    let headline;
    if (you && !aiRight) headline = "You beat the AI.";
    else if (you) headline = "You and the AI both got it.";
    else if (aiRight) headline = "The AI got this one.";
    else headline = "Neither of you got this one.";

    const aiNote = aiRight
      ? `The AI ranked it #${bought.xgb_rank_overall} out of ${round.pool_size} candidates.`
      : `The AI guessed ${esc(ai.prod_name)} instead.`;
    return `
      <div class="verdict-copy">
        <p class="verdict-headline">${headline}</p>
        <p class="verdict-note">${esc(reason(bought))} ${aiNote}</p>
      </div>
      <div class="verdict-actions">
        <button type="button" class="button-primary" data-action="next">${state.position + 1 === state.deal.length ? "See results" : "Next shopper"}</button>
        <button type="button" class="text-button verdict-toggle" data-action="toggle-xray" aria-expanded="false" aria-controls="xray-panel">Why the AI picked this</button>
      </div>`;
  }

  function choose(index, fromKeyboard = false) {
    if (state.choice !== null) return;
    const round = currentRound();
    const card = round.candidates[index];
    if (!card) return;
    state.choice = index;
    const bought = purchasedCard(round);
    const result = {
      round,
      choice: index,
      you: card === bought,
      ai: pickedBy(round, "xgb_rank_in_round") === bought,
      pop: pickedBy(round, "pop_rank_in_round") === bought,
    };
    state.results.push(result);
    state.streak = result.you ? state.streak + 1 : 0;
    state.bestStreak = Math.max(state.bestStreak, state.streak);

    dom.stage.classList.add("is-revealed");
    dom.stage.querySelectorAll(".plate").forEach((plate, i) => {
      const candidate = round.candidates[i];
      const tags = [];
      if (candidate.is_purchased) tags.push('<span class="tag tag-bought">Bought</span>');
      if (i === index && !result.you) tags.push('<span class="tag tag-you">Your pick</span>');
      if (candidate.xgb_rank_in_round === 1) tags.push('<span class="tag tag-ai">AI pick</span>');
      plate.querySelector(".plate-tags").innerHTML = tags.join("");
      plate.classList.toggle("is-purchased", candidate.is_purchased);
      plate.classList.toggle("is-choice", i === index);
      plate.classList.toggle("is-ai", candidate.xgb_rank_in_round === 1);
      plate.disabled = true;
    });
    const verdict = dom.stage.querySelector(".verdict");
    verdict.innerHTML = verdictMarkup(round, index);
    renderXray(round);
    renderDossier(round);
    updateScoreboard();
    if (fromKeyboard) verdict.querySelector('[data-action="next"]').focus({ preventScroll: true });
  }

  function next() {
    if (state.choice === null) return;
    dom.stage.classList.remove("is-revealed");
    state.position += 1;
    if (state.position >= state.deal.length) {
      renderReceipt();
      return;
    }
    renderRound();
    dom.stage.querySelector(".question").focus({ preventScroll: true });
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }

  function sourceCell(card) {
    return card.sources
      .map((key) => {
        const s = card.signals;
        const rank = key === "two_tower" ? s.tt_rank : key === "copurchase" ? s.co_rank : key === "popular" ? card.pop_rank_overall : null;
        return `<span class="source source-${key}">${SOURCE_LABEL[key]}${rank ? ` <span class="mono">#${rank}</span>` : ""}</span>`;
      })
      .join("");
  }

  function affinityCell(card) {
    const s = card.signals;
    const parts = [
      ["Bought before", s.ci_buy_cnt],
      ["Same style", s.ci_same_product_code_cnt],
      ["Same type", s.ci_same_product_type_cnt],
      ["Same colour", s.ci_same_colour_group_cnt],
    ]
      .filter(([, count]) => count > 0)
      .map(([label, count]) => `<span>${label} <span class="mono">×${count}</span></span>`);
    return parts.length ? parts.join("") : '<span class="muted">No overlap with their history</span>';
  }

  function renderXray(round) {
    const xray = dom.stage.querySelector(".xray");
    const head = round.candidates
      .map(
        (card, i) =>
          `<th scope="col" data-col="${i}"><span class="col-key mono">${i + 1}</span> ${esc(card.prod_name)}${card.is_purchased ? ' <span class="col-bought">Bought</span>' : ""}</th>`,
      )
      .join("");
    const row = (label, cell) =>
      `<tr><th scope="row">${label}</th>${round.candidates.map((card, i) => `<td data-col="${i}">${cell(card)}</td>`).join("")}</tr>`;
    xray.innerHTML = `
      <div class="xray-head">
        <h2 id="xray-title">How the AI shortlisted and ranked these four</h2>
        <p class="muted">Switch a source off to see which pieces drop off the shortlist before ranking.</p>
      </div>
      <fieldset class="source-filter">
        <legend>Retrieval sources</legend>
        ${SOURCES.map(
          (source) =>
            `<label><input type="checkbox" value="${source.key}"${state.sourcesOn.has(source.key) ? " checked" : ""}> ${source.label}</label>`,
        ).join("")}
      </fieldset>
      <p class="source-note" aria-live="polite"></p>
      <div class="table-wrap">
        <table class="signals">
          <thead><tr><th scope="col"><span class="visually-hidden">Signal</span></th>${head}</tr></thead>
          <tbody>
            ${row("Model rank", (card) => `<span class="mono">${card.xgb_rank_in_round} of 4</span><span class="sub mono">#${card.xgb_rank_overall} of ${round.pool_size} (${card.xgb_score.toFixed(2)})</span>`)}
            ${row("Shortlisted by", sourceCell)}
            ${row(
              "Sold, last 7 days",
              (card) =>
                `<span class="mono">${number.format(card.signals.item_cnt_7d)}</span><span class="sub mono">${card.signals.item_trend_7d_28d == null ? "" : `${card.signals.item_trend_7d_28d.toFixed(2)}× 4-week pace`}</span>`,
            )}
            ${row("Shopper overlap", affinityCell)}
          </tbody>
        </table>
      </div>`;
    xray.hidden = true;
    applySourceFilter(round);
  }

  function applySourceFilter(round) {
    const dropped = round.candidates.map((card) => !card.sources.some((key) => state.sourcesOn.has(key)));
    dom.stage.querySelectorAll(".plate").forEach((plate, i) => plate.classList.toggle("is-dropped", dropped[i]));
    dom.stage.querySelectorAll(".signals [data-col]").forEach((cell) => {
      cell.classList.toggle("is-dropped", dropped[Number(cell.dataset.col)]);
    });
    const off = SOURCES.filter((source) => !state.sourcesOn.has(source.key)).map((source) => source.label);
    const count = dropped.filter(Boolean).length;
    const lostBought = round.candidates.some((card, i) => card.is_purchased && dropped[i]);
    const note = dom.stage.querySelector(".source-note");
    if (!off.length) note.textContent = "All four sources on: every piece here reached the ranker.";
    else if (!count) note.textContent = `Without ${off.join(" and ")}, all four still reach the ranker through another source.`;
    else
      note.textContent = `Without ${off.join(" and ")}, ${count} of these four never ${count === 1 ? "reaches" : "reach"} the ranker${lostBought ? ", including the piece they bought" : ""}.`;
  }

  function onStageChange(event) {
    if (!event.target.matches('.source-filter input[type="checkbox"]')) return;
    if (event.target.checked) state.sourcesOn.add(event.target.value);
    else state.sourcesOn.delete(event.target.value);
    applySourceFilter(currentRound());
  }

  function onStageClick(event) {
    const plate = event.target.closest(".plate");
    if (plate && !plate.disabled) {
      choose(Number(plate.dataset.index));
      return;
    }
    const action = event.target.closest("[data-action]");
    if (!action) return;
    if (action.dataset.action === "next") next();
    if (action.dataset.action === "redeal") startDeal();
    if (action.dataset.action === "retry") load();
    if (action.dataset.action === "toggle-xray") {
      const panel = document.getElementById("xray-panel");
      if (!panel) return;
      const open = panel.hidden;
      panel.hidden = !open;
      action.setAttribute("aria-expanded", String(open));
      action.textContent = open ? "Hide breakdown" : "Why the AI picked this";
      if (open) {
        const rack = dom.stage.querySelector(".rack");
        if (rack) {
          const targetY = Math.max(0, window.scrollY + rack.getBoundingClientRect().top + rack.offsetHeight * 0.45 - 12);
          window.scrollTo({ top: targetY, behavior: "smooth" });
        }
      } else if (window.scrollY > 0) {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    }
  }

  function renderReceipt() {
    state.choice = null;
    const n = state.deal.length;
    const count = (key) => state.results.filter((result) => result[key]).length;
    const beatModel = state.results.filter((result) => result.you && !result.ai).length;
    const today = new Date().toLocaleDateString("sv-SE");
    const mark = (hit) => `<td class="mono ${hit ? "hit" : "miss"}">${hit ? "HIT" : "-"}</td>`;
    const log = state.results
      .map((result) => {
        const bought = purchasedCard(result.round);
        return `<tr><td>${esc(result.round.shopper.label.replace("Shopper ", ""))}</td><td class="log-item">${esc(bought.prod_name)}</td>${mark(result.you)}${mark(result.ai)}${mark(result.pop)}</tr>`;
      })
      .join("");
    const you = count("you");
    const ai = count("ai");
    const closing = you > ai ? "You out-shopped the model." : you === ai ? "Dead heat with the model." : "The model wins this bag.";
    dom.stage.innerHTML = `
      <div class="receipt-stage">
        <article class="receipt" aria-labelledby="receipt-title">
          <h1 id="receipt-title" class="receipt-title" tabindex="-1">NEXT WEEK'S BAG</h1>
          <p class="receipt-meta mono">Receipt ${String(state.dealNumber).padStart(4, "0")}, ${today}, ${n} rounds</p>
          <dl class="receipt-totals">
            <div class="total-you"><dt>You</dt><dd class="mono">${you}<span>/${n}</span></dd></div>
            <div><dt>Two-Stage AI (v2)</dt><dd class="mono">${ai}<span>/${n}</span></dd></div>
            <div><dt>Popularity baseline</dt><dd class="mono">${count("pop")}<span>/${n}</span></dd></div>
          </dl>
          <p class="receipt-line mono"><span>Best streak</span><span>${state.bestStreak}</span></p>
          <p class="receipt-line mono"><span>Rounds you beat the model</span><span>${beatModel}</span></p>
          <table class="receipt-log">
            <thead><tr><th scope="col">Shopper</th><th scope="col">Bought</th><th scope="col">You</th><th scope="col">AI</th><th scope="col">Pop</th></tr></thead>
            <tbody>${log}</tbody>
          </table>
          <p class="receipt-closing">${closing}</p>
          <p class="receipt-thanks mono">Tack för besöket</p>
        </article>
        <div class="receipt-actions">
          <button type="button" class="button-primary" data-action="redeal">Deal ${n} fresh shoppers</button>
          <p class="small muted">New deals draw shoppers you have not seen yet, until all ${state.rounds.length} have come by.</p>
        </div>
      </div>`;
    renderDossierSummary();
    updateScoreboard();
    dom.stage.querySelector(".receipt-title").focus({ preventScroll: true });
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }

  function renderDossierSummary() {
    dom.dossier.innerHTML = `
      <p class="dossier-kicker">Deal ${state.dealNumber} complete</p>
      <h2 class="shopper-id">${state.deal.length} shoppers, ${state.deal.length} bags</h2>
      <p class="muted dossier-note">Each round was a real customer from the held-out week. The model never saw that week while it was trained or tuned.</p>
      ${progressMarkup(false)}`;
  }

  function renderMessage(title, body, withRetry) {
    dom.dossier.innerHTML = '<p class="dossier-kicker">No shopper loaded</p>';
    dom.stage.innerHTML = `
      <div class="message">
        <h1 class="question">${title}</h1>
        ${body}
        ${withRetry ? '<button type="button" class="button-primary" data-action="retry">Try again</button>' : ""}
      </div>`;
  }

  function renderLoadError(error) {
    const fromDisk = window.location.protocol === "file:";
    const body = fromDisk
      ? `<p>Browsers will not let a page opened from disk read <code>game_data.json</code>. Serve the folder instead:</p>
         <pre><code>python -m http.server 8080 --directory docs</code></pre>
         <p>then open <code>localhost:8080</code>, or run <code>make serve</code> for the game and the live API together.</p>`
      : `<p>Fetching <code>game_data.json</code> failed (${esc(error.message)}). If you built this site yourself, regenerate the rounds with <code>make export-game</code>.</p>`;
    renderMessage("The shopper file did not load.", body, !fromDisk);
  }

  function lift(value, reference) {
    const pct = (value / reference - 1) * 100;
    return `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%`;
  }

  function renderBenchmarks() {
    const target = document.getElementById("benchmarks");
    const bench = state.data && state.data.benchmarks;
    if (!target) return;
    if (!bench || !bench.test_ndcg_at_10) {
      target.innerHTML = '<p class="muted">This build has no <code>results_summary.json</code>, so the measured results are only in the README.</p>';
      return;
    }
    const ndcg = bench.test_ndcg_at_10;
    const highlight = new Set(ndcg.highlight || []);
    const reference = ndcg.lift_reference ? ndcg.values[ndcg.lift_reference] : null;
    const ndcgRows = Object.entries(ndcg.values)
      .map(
        ([label, value]) =>
          `<tr class="${highlight.has(label) ? "is-ours" : ""}"><th scope="row">${esc(label)}</th><td class="mono">${value.toFixed(4)}</td><td class="mono lift">${highlight.has(label) && reference ? lift(value, reference) : ""}</td></tr>`,
      )
      .join("");
    const recall = bench.val_recall_at_100;
    const recallRows = recall
      ? Object.entries(recall.values)
          .map(([label, value]) => `<tr class="${(recall.highlight || []).includes(label) ? "is-ours" : ""}"><th scope="row">${esc(label)}</th><td class="mono">${value.toFixed(4)}</td></tr>`)
          .join("")
      : "";
    const steps = bench.step_latency || {};
    const stepRows = Object.entries(steps)
      .map(([step, ms]) => `<tr class="${step === "total" ? "is-ours" : ""}"><th scope="row">${esc(STEP_LABELS[step] || "Total, in process")}</th><td class="mono">${ms.p50_ms.toFixed(3)}</td><td class="mono">${ms.p95_ms.toFixed(3)}</td></tr>`)
      .join("");
    const http = bench.http_latency || {};
    const httpRows = Object.entries(http)
      .map(([run, ms]) => `<tr><th scope="row">${esc(run)}</th><td class="mono">${ms.p50_ms}</td><td class="mono">${ms.p95_ms}</td><td class="mono">${ms.p99_ms}</td><td class="mono">${ms.requests_per_s.toFixed(1)}</td></tr>`)
      .join("");
    target.innerHTML = `
      <div class="table-wrap">
        <table class="figures">
          <caption>Held-out test week, NDCG@10 over every buyer</caption>
          <thead><tr><th scope="col">Method</th><th scope="col">NDCG@10</th><th scope="col">vs ${esc(ndcg.lift_reference || "reference")}</th></tr></thead>
          <tbody>${ndcgRows}</tbody>
        </table>
      </div>
      ${recallRows ? `<details class="more"><summary>Validation week, Recall@100 for each retrieval stage</summary><div class="table-wrap"><table class="figures"><thead><tr><th scope="col">Stage</th><th scope="col">Recall@100</th></tr></thead><tbody>${recallRows}</tbody></table></div></details>` : ""}
      ${stepRows ? `<div class="table-wrap"><table class="figures"><caption>One request, step by step (milliseconds, in process)</caption><thead><tr><th scope="col">Step</th><th scope="col">p50</th><th scope="col">p95</th></tr></thead><tbody>${stepRows}</tbody></table></div>` : ""}
      ${httpRows ? `<div class="table-wrap"><table class="figures"><caption>Over HTTP with 50 simulated users (milliseconds)</caption><thead><tr><th scope="col">Run</th><th scope="col">p50</th><th scope="col">p95</th><th scope="col">p99</th><th scope="col">req/s</th></tr></thead><tbody>${httpRows}</tbody></table></div>` : ""}`;
  }

  function renderDeckNotes() {
    const target = document.getElementById("deck-notes");
    if (!target || !state.data) return;
    const meta = state.data.meta;
    const curation = meta.curation || {};
    const pct = (share) => `${Math.round(share * 100)}%`;
    target.innerHTML = `
      <p>The ${meta.n_rounds} rounds come from ${number.format(meta.test_shoppers)} real customers who bought something between ${esc(meta.test_window.start)} and ${esc(meta.test_window.end)}. Each round shows one of them, the pieces they bought before, and four pieces from their own shortlist of about ${Math.round(meta.mean_pool_size)}: one they bought that week and the three the model rated highest among those they skipped, drawn from different sources where possible.</p>
      <p>The deck is mixed on purpose so that it is neither a walkover for the model nor rigged against it: ${curation.ai_discovery || 0} rounds where the model ranks a piece first that the shopper had never bought, ${curation.ai_repeat || 0} where it ranks a repeat purchase first, and ${curation.hard || 0} where it ranks the real purchase below a distractor. On this deck the model picks right in ${pct(meta.ai_round_accuracy)} of rounds and the best-seller list in ${pct(meta.pop_round_accuracy)}. Those shares describe the deck, not the model; the NDCG@10 above is the honest score over every buyer.</p>
      <p>Shoppers are numbered from 101 in deck order; no customer id leaves the pipeline. Prices are the average paid before the test week. The Kaggle data divides every price by 590, which turns 29.99 into 0.0508; the game multiplies it back. The currency is not published, so the dollar sign is only a stand-in.</p>`;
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
    const status = document.getElementById("api-status");
    try {
      const health = await fetchJson("health", API_TIMEOUT_MS);
      if (!health || health.status !== "ok") throw new Error("not the recommender");
    } catch (error) {
      status.textContent = "No recommender is running behind this copy of the page, so the live explorer is switched off.";
      document.getElementById("api-offline").hidden = false;
      return;
    }
    status.textContent = "Connected: this page is being served by the recommender API, so every request below runs the real model.";
    document.getElementById("api-live").hidden = false;
    try {
      const sample = await fetchJson("customers/sample?limit=6", API_TIMEOUT_MS * 4);
      renderSampleChips(sample);
    } catch (error) {
      document.getElementById("api-chips").innerHTML = '<p class="muted small">Could not load sample customers.</p>';
    }
  }

  function renderSampleChips(sample) {
    const chip = (id, kind) =>
      `<button type="button" class="chip" data-customer="${esc(id)}" title="${esc(id)}"><span class="chip-kind">${kind}</span> <span class="mono">${esc(id.slice(0, 10))}…</span></button>`;
    document.getElementById("api-chips").innerHTML = `
      <p class="small muted">Sample customers from the serving snapshot</p>
      <div class="chip-row">
        ${(sample.warm || []).map((id) => chip(id, "Warm")).join("")}
        ${(sample.cold_start || []).map((id) => chip(id, "Cold start")).join("")}
      </div>`;
  }

  function waterfall(timings, roundTripMs) {
    const steps = Object.keys(STEP_LABELS).filter((step) => step in timings);
    const total = timings.total ?? steps.reduce((sum, step) => sum + timings[step], 0);
    const scale = total || 1;
    let offset = 0;
    const rows = steps
      .map((step) => {
        const ms = timings[step];
        const row = `
          <div class="fall-row">
            <span class="fall-label">${STEP_LABELS[step]}</span>
            <span class="fall-track"><span class="fall-bar" style="left:${((100 * offset) / scale).toFixed(2)}%;width:${Math.max((100 * ms) / scale, 0.6).toFixed(2)}%"></span></span>
            <span class="fall-value mono">${ms.toFixed(3)} ms</span>
          </div>`;
        offset += ms;
        return row;
      })
      .join("");
    return `
      <div class="waterfall" role="group" aria-label="Request timing by step">
        ${rows}
        <div class="fall-row fall-total">
          <span class="fall-label">Total in the model</span>
          <span class="fall-track"><span class="fall-bar" style="left:0;width:100%"></span></span>
          <span class="fall-value mono">${total.toFixed(3)} ms</span>
        </div>
        <p class="small muted">Round trip from this browser: <span class="mono">${roundTripMs.toFixed(1)} ms</span>.</p>
      </div>`;
  }

  async function recommend(customerId, k) {
    const result = document.getElementById("api-result");
    result.innerHTML = '<p class="muted">Ranking…</p>';
    const url = `recommend/${encodeURIComponent(customerId)}?k=${k}&include_timings=true`;
    const started = performance.now();
    try {
      const body = await fetchJson(url, API_TIMEOUT_MS * 4);
      const roundTrip = performance.now() - started;
      const items = body.items
        .map((articleId, i) => {
          const article = state.articles.get(articleId);
          return article
            ? `<li><span class="rec-rank mono">${i + 1}</span><span class="thumb">${garment(article)}</span><span><span class="history-name">${esc(article.prod_name)}</span><span class="history-meta">${swatch(article)}${esc(colourName(article))}, ${esc(article.product_type_name)}</span></span></li>`
            : `<li><span class="rec-rank mono">${i + 1}</span><span class="thumb thumb-empty" aria-hidden="true"></span><span><span class="history-name mono">Article ${esc(articleId)}</span><span class="history-meta">Not in the game's catalogue sample</span></span></li>`;
        })
        .join("");
      const source =
        body.source === "ranked"
          ? "Ranked by the two-stage model."
          : "No purchase history for this id, so it gets last week's best sellers (the cold-start fallback).";
      result.innerHTML = `
        <p><strong>${body.items.length} pieces.</strong> ${source}</p>
        ${body.timings_ms ? waterfall(body.timings_ms, roundTrip) : ""}
        <ol class="rec-list">${items}</ol>`;
    } catch (error) {
      result.innerHTML = `<p class="error">The request failed (${esc(error.message)}).</p>`;
    }
  }

  function wireApi() {
    const form = document.getElementById("api-form");
    if (!form) return;
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const id = form.elements["customer-id"].value.trim();
      if (id) recommend(id, form.elements.k.value);
    });
    document.getElementById("api-chips").addEventListener("click", (event) => {
      const chip = event.target.closest(".chip");
      if (!chip) return;
      form.elements["customer-id"].value = chip.dataset.customer;
      recommend(chip.dataset.customer, form.elements.k.value);
    });
  }

  function hasSeenIntro() {
    try {
      return window.localStorage.getItem(ONBOARD_KEY) === "1";
    } catch (error) {
      return false;
    }
  }

  function markIntroSeen() {
    try {
      window.localStorage.setItem(ONBOARD_KEY, "1");
    } catch (error) {
      /* Private windows may refuse storage; the intro simply closes for this session. */
    }
  }

  function openIntro(fromButton) {
    if (!dom.intro || typeof dom.intro.showModal !== "function" || dom.intro.open) return;
    if (dom.introStart) dom.introStart.textContent = fromButton ? "Back to game" : "Start playing";
    dom.intro.showModal();
  }

  function closeIntro() {
    markIntroSeen();
    if (dom.intro && dom.intro.open) dom.intro.close();
  }

  function wireIntro() {
    if (!dom.intro) return;
    if (dom.introStart) dom.introStart.addEventListener("click", closeIntro);
    if (dom.openRules) dom.openRules.addEventListener("click", () => openIntro(true));
    dom.intro.addEventListener("close", markIntroSeen);
    dom.intro.addEventListener("click", (event) => {
      if (event.target === dom.intro) closeIntro();
    });
    if (!hasSeenIntro() && window.location.hash !== "#model") {
      openIntro(false);
    }
  }

  function onKeydown(event) {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
    if (dom.intro && dom.intro.open) return;
    if (document.getElementById("view-play").hidden || !state.deal.length) return;
    if (event.target instanceof Element && event.target.closest("input, select, textarea, [contenteditable]")) return;
    if (/^[1-4]$/.test(event.key) && state.choice === null && dom.stage.querySelector(".plate")) {
      event.preventDefault();
      choose(Number(event.key) - 1, true);
    } else if (event.key === "Enter" && state.choice !== null && !(event.target instanceof Element && event.target.closest("button:not(:disabled), a, summary"))) {
      event.preventDefault();
      next();
    }
  }

  function indexArticles() {
    state.rounds.forEach((round) => {
      [...round.history, ...round.candidates].forEach((article) => state.articles.set(article.article_id, article));
    });
  }

  async function load() {
    dom.stage.innerHTML = '<p class="muted loading">Pulling shopper files…</p>';
    try {
      const [dataResponse, manifestResponse] = await Promise.all([
        fetch(DATA_URL, { cache: "no-cache" }),
        fetch(PHOTO_MANIFEST_URL, { cache: "no-cache" }).catch(() => null),
      ]);
      if (!dataResponse.ok) throw new Error(`HTTP ${dataResponse.status}`);
      state.data = await dataResponse.json();
      if (manifestResponse && manifestResponse.ok) {
        const list = await manifestResponse.json().catch(() => []);
        if (Array.isArray(list)) state.photos = new Set(list);
      }
    } catch (error) {
      renderLoadError(error);
      return;
    }
    state.rounds = Array.isArray(state.data.rounds)
      ? state.data.rounds.filter((round) => Array.isArray(round.candidates) && round.candidates.length === 4 && purchasedCard(round))
      : [];
    renderBenchmarks();
    renderDeckNotes();
    if (!state.rounds.length) {
      renderMessage(
        "No rounds in this build yet.",
        "<p><code>game_data.json</code> loaded but holds no playable rounds. Generate them from the test week with <code>make export-game</code>.</p>",
        false,
      );
      return;
    }
    indexArticles();
    const saved = readProgress(state.rounds.length);
    state.order = saved ? saved.order : shuffle(range(state.rounds.length));
    state.cursor = saved ? Math.min(saved.cursor, state.order.length) : 0;
    state.dealNumber = saved && Number.isInteger(saved.dealNumber) ? saved.dealNumber : 0;
    startDeal();
  }

  function init() {
    document.querySelectorAll("[data-year]").forEach((node) => {
      node.textContent = String(new Date().getFullYear());
    });
    wireTabs();
    wireIntro();
    wireApi();
    dom.dossier.addEventListener("click", onDossierClick);
    dom.stage.addEventListener("click", onStageClick);
    dom.stage.addEventListener("change", onStageChange);
    document.addEventListener(
      "error",
      (event) => {
        const target = event.target;
        if (!(target instanceof HTMLImageElement) || !target.classList.contains("garment-photo")) return;
        const article = state.articles.get(target.dataset.articleId);
        if (article && garments) target.outerHTML = garments.render(article, uid());
      },
      true,
    );
    document.addEventListener("keydown", onKeydown);
    load();
  }

  init();
})();
