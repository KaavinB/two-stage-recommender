/*
  Next Week's Bag: the game, the bag, the model page and the live API explorer.

  Works the same on GitHub Pages and behind FastAPI: every request is relative to the page,
  and the API explorer only appears when GET health answers like the recommender does.
*/
(function () {
  "use strict";

  const DEAL_SIZE = 8;
  const DATA_URL = "game_data.json";
  const PHOTO_MANIFEST_URL = "images/manifest.json";
  const HD_MANIFEST_URL = "images/hd/manifest.json";
  const SLOW_DATA_MS = 1200;
  const HD_TIMEOUT_MS = 1800;
  const PROGRESS_KEY = "nwb-progress-v1";
  const ONBOARD_KEY = "nwb-onboarded-v3";
  const API_TIMEOUT_MS = 2500;
  const SORT_MS = 360;
  // The gaps before the AI's tag and before Bought. In a round the second is longer, because the
  // eye has to reach the AI's card first. The demo is slower, because its colours are new.
  const ROUND_GAPS_MS = [260, 300];
  const DEMO_GAPS_MS = [360, 360];
  const SNAP_MS = 160;
  const SNAP_EASING = "cubic-bezier(0.2, 0, 0, 1)";
  const SCORE_MS = 600;
  const DRAWER_MS = 280;
  const LANDING_GRACE_MS = 200;
  const AUTO_SORT_DELAY_MS = 650;
  const TAG_CLEARANCE = 8;
  const TAG_ROOM = 60;

  const OPENING_ROUND_ID = 27;

  // An invented shopper built from real photographs. None of these pieces is ever one of the four
  // in a real round, so the demo gives nothing away.
  const DEMO = {
    history: [
      { id: "0615307003", title: "Tartan shirt", note: "Men's" },
      { id: "0826776001", title: "Tartan trousers", note: "Women's" },
      { id: "0663851001", title: "Tartan shirt", note: "Children's" },
    ],
    pieces: [
      { id: "0667411001", title: "Sausage socks", isAiPick: true, verdict: "Same pick as the AI. They bought the tartan dress." },
      { id: "0623275006", title: "Tartan shirt dress", isBought: true, verdict: "You got it. The AI picked sausage socks." },
      { id: "0681264008", title: "Bee socks", verdict: "Missed. They bought the tartan dress." },
    ],
    key: [
      { tag: "you", meaning: "Your guess" },
      { tag: "ai", meaning: "AI guess" },
      { tag: "bought", meaning: "Actual purchase" },
    ],
  };
  const DEMO_IDS = [...DEMO.history, ...DEMO.pieces].map(({ id }) => id);

  const TAGS = {
    bought: '<span class="label label-bought">Bought</span>',
    you: '<span class="label label-you">Your pick</span>',
    ai: '<span class="label label-ai">AI pick</span>',
    missed: '<span class="label">Missed</span>',
  };

  const SOURCES = [
    { key: "two_tower", label: "You may also like", rank: (card) => card.signals.tt_rank, example: "0706016003" },
    { key: "copurchase", label: "Others also bought", rank: (card) => card.signals.co_rank, example: "0751471038" },
    { key: "repeat", label: "Buy it again", rank: () => null, example: "0863646003" },
    { key: "popular", label: "Best sellers", rank: (card) => card.pop_rank_overall, example: "0896169005" },
  ];
  const SORTS = [
    { key: "dealt", label: "As dealt", value: (card, index) => index },
    { key: "recommender", label: "AI rank", value: (card) => card.xgb_rank_in_round },
    { key: "popular", label: "Best sellers", value: (card) => card.pop_rank_in_round },
  ];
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

  const PATTERN_WORDS = {
    "All over pattern": "patterned",
    "Placement print": "printed",
    "Front print": "printed",
    "Other structure": "textured",
    "Colour blocking": "block-coloured",
    "Mixed solid/pattern": "part patterned",
    "Application/3D": "appliqued",
    Check: "checked",
    Contrast: "contrast trim",
    Dot: "dotted",
    Embroidery: "embroidered",
    Stripe: "striped",
  };
  const TYPE_TITLES = {
    "Hair/alice band": "Hairband",
    "Hat/brim": "Hat",
    "Leggings/Tights": "Leggings",
    "Night gown": "Nightdress",
    "Outdoor Waistcoat": "Gilet",
    "Swimwear bottom": "Swim briefs",
    "Underwear bottom": "Briefs",
    "Underwear Tights": "Tights",
  };
  const DETAIL_START =
    /\s+(?:with|that|which|made|containing|designed|featuring|and an?)\b|[.;:(]|\s[–-]\s|\s+in (?:a (?:slightly|relaxed|narrow|looser)|relaxed fit|narrow cut|various)/i;
  const PLAIN_FABRIC = /\s+in (?:a |an )?(?:soft(?:,|\b)\s*)?(?:woven fabric|weave|fast-drying functional fabric)$/i;
  const KEEPS_CAPITAL = /^(?:[A-Z]-|Brazilian\b|Oxford\b)/;
  const MAX_TITLE = 52;

  // Controls that do something of their own on Enter, so it must not also move the round on.
  const OWN_ENTER = '[data-action], [data-open], [role="tab"], .past, a, summary';

  const number = new Intl.NumberFormat("en-US");
  const listNames = new Intl.ListFormat("en-GB", { type: "conjunction" });
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const phone = window.matchMedia("(max-width: 599px)");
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
    whyOpen: false,
    sourcesOn: new Set(),
    sortBy: "dealt",
    autoSortTimer: 0,
    reveal: null,
    landedAt: -Infinity,
    demoDue: false,
    demoChoice: null,
    firstShopper: false,
    nudgeWhy: false,
    detail: null,
    articles: new Map(),
    photos: new Set(),
    hdPhotos: new Set(),
    slowNet: false,
    nextUid: 0,
  };

  const byId = (id) => document.getElementById(id);
  const dom = {
    tabs: Array.from(document.querySelectorAll('[role="tab"]')),
    play: byId("view-play"),
    rail: byId("rail"),
    stage: byId("stage"),
    bagButton: byId("bag-button"),
    bagCount: byId("bag-count"),
    detail: byId("detail-drawer"),
    bag: byId("bag-drawer"),
    help: byId("help-drawer"),
    helpStart: byId("help-start"),
    helpReplay: byId("help-replay"),
    demo: byId("demo-dialog"),
    demoWall: byId("demo-wall"),
    demoKey: byId("demo-key"),
    demoVerdict: byId("demo-verdict"),
    demoSkip: byId("demo-skip"),
    demoStart: byId("demo-start"),
  };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  }

  function upperFirst(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function lowerFirst(text) {
    return KEEPS_CAPITAL.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1);
  }

  function ordinal(n) {
    const tens = n % 100;
    const suffix = tens >= 11 && tens <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";
    return `${n}${suffix}`;
  }

  function times(n) {
    return n === 1 ? "once" : n === 2 ? "twice" : `${n} times`;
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

  // Catalogue names such as "Brentwood HW Mom Twill TRS" are internal; the description opens
  // with the shop's own wording, so the title is that opening, cut before the details start.
  function productTitle(article) {
    const capitalise = (match, letter) => letter.toUpperCase();
    let title = (article.detail_desc || "")
      .replace(/^(?:Shaping|Conscious)\.\s+/i, "")
      .replace(/^5-pocket,?\s+(\w)/i, capitalise)
      .split(DETAIL_START)[0]
      .replace(/\bin an?\s+/i, "in ")
      .replace(/\bin (?:soft|lightweight|airy|sturdy),?\s+/i, "in ")
      .replace(/\bsoft jersey\b/i, "jersey")
      .replace(/^(?:Soft|Lightweight),\s+(\w)/, capitalise)
      .replace(/^A pair of (\w)/, capitalise)
      .replace(/washed, /i, "washed ")
      .replace(PLAIN_FABRIC, "")
      .replace(/,$/, "")
      .trim();
    if (title.length > MAX_TITLE) title = title.split(/\s+in\s+/)[0];
    if (title.length < 4) title = typeTitle(article);
    const pack = /(\d+)\s?-?\s?p(?:k|ack)?\b/i.exec(article.prod_name || "");
    return pack && Number(pack[1]) > 1 ? `${pack[1]}-pack ${lowerFirst(title)}` : title;
  }

  function typeTitle(article) {
    const type = article.product_type_name;
    if (type && type !== "Unknown") return TYPE_TITLES[type] || type;
    return article.department_name || article.prod_name || "Piece";
  }

  function shortTitle(article) {
    return lowerFirst(productTitle(article).split(/\s+(?:in|of|woven)\s+/)[0]);
  }

  function colourName(article) {
    const name = (article.colour_group_name || "").replace(/^Other\s+/i, "").toLowerCase();
    return name ? upperFirst(name) : "Colour not listed";
  }

  function colourLine(article) {
    const pattern = article.graphical_appearance_name;
    if (!pattern || pattern === "Solid") return colourName(article);
    const word = PATTERN_WORDS[pattern] || pattern.toLowerCase();
    const alreadySaid = productTitle(article).toLowerCase().includes(word);
    return alreadySaid ? colourName(article) : `${colourName(article)}, ${word}`;
  }

  function wholeDollars(article) {
    return Math.round(Number((article.price_display || "").replace(/[^0-9.]/g, ""))) || 0;
  }

  function priceLabel(article) {
    const price = wholeDollars(article);
    return price ? `$${number.format(price)}` : "";
  }

  function shopperName(round) {
    return round.shopper.label.replace("#", "");
  }

  function shopperNote(shopper) {
    const online = shopper.online_share_pct;
    const parts = [];
    if (shopper.age_label && shopper.age_label !== "Age unspecified") parts.push(shopper.age_label);
    if (online != null) {
      if (online >= 75) parts.push("shops mostly online");
      else if (online <= 25) parts.push("shops mostly in store");
      else parts.push("shops online and in store");
    }
    return parts.length ? upperFirst(parts.join(", ")) : "Shopped in September 2020";
  }

  function connectionIsSlow() {
    const conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    if (!conn) return false;
    if (conn.saveData) return true;
    if (conn.effectiveType && ["slow-2g", "2g", "3g"].includes(conn.effectiveType)) return true;
    if (typeof conn.downlink === "number" && conn.downlink > 0 && conn.downlink < 1.2) return true;
    return false;
  }

  function wireNetworkHint() {
    state.slowNet = connectionIsSlow();
    const conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    if (conn && typeof conn.addEventListener === "function") {
      conn.addEventListener("change", () => {
        state.slowNet = connectionIsSlow();
      });
    }
  }

  function useHd(articleId) {
    return !state.slowNet && state.hdPhotos.has(articleId);
  }

  function downgradePhoto(photo) {
    const id = photo.dataset.articleId;
    if (!id || photo.dataset.tier !== "hd" || !state.photos.has(id)) return false;
    photo.dataset.tier = "standard";
    photo.width = 320;
    photo.height = 480;
    photo.src = `images/${id}.webp`;
    return true;
  }

  function watchHdPhotos(container) {
    if (!container || state.slowNet) return;
    container.querySelectorAll('img.garment-photo[data-tier="hd"]').forEach((photo) => {
      if (photo.complete) return;
      const timer = window.setTimeout(() => {
        if (!photo.isConnected || photo.complete) return;
        state.slowNet = true;
        downgradePhoto(photo);
      }, HD_TIMEOUT_MS);
      const clear = () => window.clearTimeout(timer);
      photo.addEventListener("load", clear, { once: true });
      photo.addEventListener("error", clear, { once: true });
    });
  }

  function garment(article, { hd = false, loading = "eager" } = {}) {
    const id = article && article.article_id;
    if (id && hd && useHd(id)) {
      const safeId = esc(id);
      return `<img class="garment-photo" src="images/hd/${safeId}.webp" alt="" width="640" height="960" data-article-id="${safeId}" data-tier="hd" loading="${loading}" decoding="async">`;
    }
    if (id && state.photos.has(id)) {
      const safeId = esc(id);
      return `<img class="garment-photo" src="images/${safeId}.webp" alt="" width="320" height="480" data-article-id="${safeId}" data-tier="standard" loading="${loading}" decoding="async">`;
    }
    return drawing(article);
  }

  function drawing(article) {
    state.nextUid += 1;
    return garments ? garments.render(article, state.nextUid) : "";
  }

  function preloadRound(round) {
    if (state.slowNet || !round) return;
    round.history.forEach((article) => {
      if (state.photos.has(article.article_id)) new Image().src = `images/${article.article_id}.webp`;
    });
    round.candidates.forEach((article) => {
      const id = article.article_id;
      if (useHd(id)) new Image().src = `images/hd/${id}.webp`;
      else if (state.photos.has(id)) new Image().src = `images/${id}.webp`;
    });
  }

  function readProgress(total) {
    try {
      const saved = JSON.parse(window.localStorage.getItem(PROGRESS_KEY) || "null");
      const valid =
        saved &&
        saved.total === total &&
        Number.isInteger(saved.cursor) &&
        Array.isArray(saved.order) &&
        saved.order.length > 0 &&
        saved.order.every((i) => Number.isInteger(i) && i >= 0 && i < total);
      return valid ? saved : null;
    } catch (error) {
      return null;
    }
  }

  function saveProgress() {
    try {
      window.localStorage.setItem(PROGRESS_KEY, JSON.stringify({ total: state.rounds.length, order: state.order, cursor: state.cursor }));
    } catch (error) {
      /* Private windows may refuse storage; the game then forgets which shoppers were seen. */
    }
  }

  // New players open on a shopper with a clear clue. The few shoppers who own a piece from the
  // demo come last, so the tartan is not back on screen straight away.
  function openingOrder() {
    const group = (i) => {
      const round = state.rounds[i];
      if (round.round_id === OPENING_ROUND_ID) return 0;
      return round.history.some((article) => DEMO_IDS.includes(article.article_id)) ? 2 : 1;
    };
    return shuffle(range(state.rounds.length)).sort((a, b) => group(a) - group(b));
  }

  // Deals walk through a shuffled order of every round, so a player meets each shopper once
  // before any comes back. A first visit is saved once the demo is behind it, so reloading halfway
  // through the demo does not use up the opening shoppers.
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
    if (hasSeenOnboarding()) saveProgress();
    return deal;
  }

  function startDeal() {
    if (state.deal.length) graduate();
    state.deal = drawDeal();
    state.position = 0;
    state.results = [];
    renderRound();
    window.scrollTo(0, 0);
  }

  function currentRound() {
    return state.rounds[state.deal[state.position]];
  }

  function dealFinished() {
    return state.deal.length > 0 && state.position >= state.deal.length;
  }

  function boughtCard(round) {
    return round.candidates.find((card) => card.is_purchased);
  }

  function topCard(round, rankField) {
    return round.candidates.find((card) => card[rankField] === 1);
  }

  function countOf(key) {
    return state.results.filter((result) => result[key]).length;
  }

  function pieces(n) {
    return `${n} ${n === 1 ? "piece" : "pieces"}`;
  }

  function bagTotal() {
    const total = state.results.reduce((sum, { round }) => sum + wholeDollars(boughtCard(round)), 0);
    return `${pieces(state.results.length)}, $${number.format(total)} in total`;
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

  function cardLabel(card, index, facts) {
    const action = state.choice === null ? "Pick" : "Details,";
    const parts = [`${action} piece ${index + 1} of 4: ${productTitle(card)}`, colourLine(card), priceLabel(card), ...facts];
    return parts.filter(Boolean).join(", ");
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

  function productAt(index, wall = dom.stage) {
    return wall.querySelector(`.product[data-index="${index}"]`);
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

  // Plays the beats of a reveal one after another, so each tag is read before the next arrives.
  // Only the next beat ever has a timer, so landing or dropping the rest leaves nothing behind.
  function playReveal(beats, gapsMs) {
    if (reducedMotion.matches) {
      beats.forEach((beat) => beat());
      return;
    }
    const reveal = { left: beats.slice(), timer: 0 };
    state.reveal = reveal;
    const playNext = () => {
      const beat = reveal.left.shift();
      if (reveal.left.length) reveal.timer = window.setTimeout(playNext, gapsMs[beats.length - reveal.left.length - 1]);
      else endReveal();
      beat();
    };
    playNext();
  }

  function endReveal() {
    cancelReveal();
    state.landedAt = performance.now();
  }

  function cancelReveal() {
    window.clearTimeout(state.reveal?.timer);
    state.reveal = null;
  }

  // Lands every tag still to come. Anything that leaves the four cards calls this first, so the
  // bag, the drawers and the other tab never meet a round that is half told.
  function settleReveal() {
    if (!state.reveal) return;
    const { left } = state.reveal;
    endReveal();
    left.forEach((beat) => beat());
  }

  // A press this soon after the last tag was aimed at the reveal, not at what has just appeared.
  function hasJustLanded() {
    return performance.now() - state.landedAt < LANDING_GRACE_MS;
  }

  // Your pick, then the AI's, then the answer. A card that is both picks keeps the red frame, so
  // the AI's tag never looks as if it replaced yours.
  function revealTags(board, { you, ai, bought }, gapsMs, onLand) {
    const land = (tag, index, frame) => {
      const product = productAt(index, board);
      const labels = product.querySelector(".labels");
      if (frame) product.classList.add(frame);
      labels.insertAdjacentHTML("beforeend", TAGS[tag]);
      snap(labels.lastElementChild);
      onLand(tag, index);
    };
    board.classList.add("is-picking");
    playReveal(
      [
        () => land("you", you, "is-choice"),
        () => land("ai", ai, ai !== you && "is-ai"),
        () => {
          board.classList.replace("is-picking", "is-revealed");
          land("bought", bought, "is-bought");
        },
      ],
      gapsMs,
    );
  }

  // Animated from here rather than by a class, because a CSS animation starts again whenever its
  // element is re-rendered, sorted, or hidden and shown.
  function snap(element) {
    if (reducedMotion.matches) return;
    element.animate([{ transform: "scale(1.3)" }, { transform: "none" }], { duration: SNAP_MS, easing: SNAP_EASING });
  }

  // The count is small and far from the cards, so it also turns the green of Bought and fades back.
  function tickCount(count) {
    if (reducedMotion.matches) return;
    const color = "var(--color-bought)";
    count.animate([{ transform: "scale(1.3)", color, easing: SNAP_EASING }, { transform: "none", color, offset: SNAP_MS / SCORE_MS }, {}], SCORE_MS);
  }

  function canDemo() {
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
  function offerDemo() {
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

  function onDemoKeydown(event, target) {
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

  // On a phone the verdict sticks to the bottom edge, where it can cover the tags. Tags sit on the
  // foot of a photo, so passing the photos makes room for all four before any answer is given.
  function clearTagsOfDock(selector = ".label") {
    if (!phone.matches) return;
    const feet = Array.from(dom.stage.querySelectorAll(`.wall ${selector}`), (element) => element.getBoundingClientRect().bottom);
    const dockTop = window.innerHeight - dom.stage.querySelector(".dock").offsetHeight;
    const covered = Math.max(...feet) + TAG_CLEARANCE - dockTop;
    const above = Math.min(...feet) - TAG_ROOM;
    if (covered <= 0 && above >= 0) return;
    const { top } = dom.stage.querySelector(".wall").getBoundingClientRect();
    window.scrollBy({ top: covered > 0 ? Math.max(covered, top) : above, behavior: reducedMotion.matches ? "auto" : "smooth" });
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

  function cancelAutoSort() {
    window.clearTimeout(state.autoSortTimer);
  }

  // The first real shopper comes with a few cues. They go for good once the player moves on.
  function graduate() {
    if (!state.firstShopper) return;
    state.firstShopper = false;
    markOnboarded();
  }

  // The strongest plain-language reason, taken from the signals the ranker saw.
  function reason(card) {
    const s = card.signals;
    if (s.ci_buy_cnt > 0) return `They had bought the ${shortTitle(card)} before.`;
    if (s.ci_same_product_code_cnt > 0) return "They already had this style in another colour.";
    if (s.co_rank) return "Shoppers with similar orders often buy it too.";
    if (s.ci_same_product_type_cnt > 1) return `They had bought ${s.ci_same_product_type_cnt} pieces of this type before.`;
    if (s.tt_rank) return "It is close to what they usually buy.";
    if (card.pop_rank_overall === 1) return "It was the best seller the week before.";
    if (card.pop_rank_overall) return `It was number ${card.pop_rank_overall} on the best-seller list the week before.`;
    return "Nothing in their order history suggests it.";
  }

  function styleCode(article) {
    return article.article_id.slice(0, 7);
  }

  // Four near-identical trousers can share a round, so the name falls back to whatever sets the
  // recommender's piece apart from the bought one.
  function apartFrom(picked, bought) {
    const colour = colourName(picked).toLowerCase();
    const sameColour = colour === colourName(bought).toLowerCase();
    if (styleCode(picked) === styleCode(bought) && !sameColour) return `it in ${colour}`;
    if (shortTitle(picked) !== shortTitle(bought)) return `the ${shortTitle(picked)}`;
    if (!sameColour) return `the ${colour} ${shortTitle(picked)}`;
    if (productTitle(picked) !== productTitle(bought)) return `the ${lowerFirst(productTitle(picked))}`;
    return "one very like it";
  }

  // Two of the four can share a name, so the colour tells them apart.
  function nameAmongFour(card, round) {
    const title = shortTitle(card);
    const isShared = round.candidates.some((other) => other !== card && shortTitle(other) === title);
    return isShared ? `${colourName(card).toLowerCase()} ${title}` : title;
  }

  function verdict(round, choice) {
    const bought = boughtCard(round);
    const aiPick = topCard(round, "xgb_rank_in_round");
    const you = round.candidates[choice] === bought;
    const aiRight = aiPick === bought;
    let headline = "Neither of you got it";
    if (you && aiRight) headline = "You both got it";
    else if (you) headline = "You got it";
    else if (aiRight) headline = "The AI got it";
    const note = aiRight
      ? `The AI ranked it ${ordinal(bought.xgb_rank_overall)} of ${round.pool_size}.`
      : `The AI chose ${apartFrom(aiPick, bought)}.`;
    return { headline, note: `${reason(bought)} ${note}` };
  }

  function setVerdict({ headline, note }) {
    dom.stage.querySelector(".verdict-copy").innerHTML = `<h2>${esc(headline)}</h2><p>${esc(note)}</p>`;
  }

  function labelsFor(card, isYourPick, isMissed = false) {
    return [isYourPick && TAGS.you, card.xgb_rank_in_round === 1 && TAGS.ai, card.is_purchased && TAGS.bought, isMissed && TAGS.missed]
      .filter(Boolean)
      .join("");
  }

  // The result is recorded at once and shown on the last beat, so no interruption can lose it.
  function choose(index, { fromKeyboard = false, fromDrawer = false } = {}) {
    if (state.choice !== null) return;
    const round = currentRound();
    const bought = boughtCard(round);
    const aiPick = topCard(round, "xgb_rank_in_round");
    const focused = document.activeElement;
    const [aiGap, boughtGap] = ROUND_GAPS_MS;
    state.choice = index;
    state.results.push({
      round,
      choice: index,
      you: round.candidates[index] === bought,
      recommender: aiPick === bought,
      popular: topCard(round, "pop_rank_in_round") === bought,
    });
    saveProgress();
    revealTags(
      dom.stage.querySelector(".board"),
      { you: index, ai: round.candidates.indexOf(aiPick), bought: round.candidates.indexOf(bought) },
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

  function showResult(round, index) {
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
    window.scrollTo(0, 0);
  }

  function sourcesMarkup(card) {
    return SOURCES.filter((source) => card.sources.includes(source.key))
      .map((source) => {
        const rank = source.rank(card);
        return `<span data-source="${source.key}">${source.label}${rank ? `, ${ordinal(rank)}` : ""}</span>`;
      })
      .join("");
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
    const rows = [
      ["Ranked", `<span>${ordinal(card.xgb_rank_in_round)} of 4</span><small>${ordinal(card.xgb_rank_overall)} of ${round.pool_size} overall</small>`],
      ["Found in", sourcesMarkup(card)],
      ["Sold last week", `<span>${number.format(card.signals.item_cnt_7d)}</span>${pace == null ? "" : `<small>${pace.toFixed(1)} times its 4-week pace</small>`}`],
      ["In their history", historyMarkup(card)],
    ];
    return rows.map(([term, detail]) => `<div><dt>${term}</dt><dd>${detail}</dd></div>`).join("");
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
    else if (name === "retry") load();
    else if (name === "review") openBagDetails(Number(event.target.closest("[data-result]").dataset.result));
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

  function openChoiceDetails(index) {
    const round = currentRound();
    const order = Array.from(dom.stage.querySelectorAll(".product"), (product) => Number(product.dataset.index));
    openDetails(
      order.map((i) => ({ article: round.candidates[i], round, kind: "choice", index: i })),
      order.indexOf(index),
    );
  }

  function openBagDetails(position) {
    openDetails(
      state.results.map(({ round }) => ({ article: boughtCard(round), round, kind: "choice", index: round.candidates.indexOf(boughtCard(round)) })),
      position,
    );
  }

  function openDetails(items, position) {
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

  function wardrobeNote(article, round) {
    if (round.history.some((item) => item.article_id === article.article_id)) return "They already have this piece";
    const sibling = round.history.find((item) => styleCode(item) === styleCode(article));
    if (sibling) return `They already have this style in ${colourName(sibling).toLowerCase()}`;
    const sameType = round.history.filter((item) => item.product_type_name === article.product_type_name).length;
    if (sameType) return `${sameType} of their ${round.history.length} recent pieces ${sameType === 1 ? "is" : "are"} the same type`;
    return "Nothing like it among their recent pieces";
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
      choose(items[position].index, { fromKeyboard: event.detail === 0, fromDrawer: true });
    }
  }

  function onDetailKeydown(event) {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    stepDetails(event.key === "ArrowLeft" ? -1 : 1);
  }

  function outcomeText(hit) {
    return hit ? "Picked it" : "Picked another piece";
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

  function renderBagActions(confirming) {
    const foot = byId("bag-foot");
    foot.hidden = !state.deal.length || state.demoDue;
    foot.innerHTML = confirming
      ? `<p>This empties your bag and starts with 8 new shoppers.</p>
         <div class="button-pair">
           <button type="button" class="button button-secondary" data-bag="keep">Keep playing</button>
           <button type="button" class="button" data-bag="restart">Start again</button>
         </div>`
      : `${dealFinished() ? '<button type="button" class="button" data-bag="view">View full bag</button>' : ""}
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
      selectTab(dom.tabs[0]);
      if (name !== "view") startDeal();
      dom.stage.querySelector("h1").focus({ preventScroll: true });
    }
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
    state.choice = null;
    resetWhy();
    dom.rail.hidden = true;
    dom.play.classList.add("is-bag");
    dom.stage.innerHTML = `
      <div class="bag-page">
        <div>
          <h1 tabindex="-1">Your bag</h1>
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
          <button type="button" class="button" data-action="new-deal">Next ${total} shoppers</button>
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

  function renderResults() {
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

  function renderShopperNotes() {
    const { meta } = state.data;
    const opener = state.rounds.find((round) => round.round_id === OPENING_ROUND_ID);
    const percent = (share) => `${Math.round(share * 100)}%`;
    byId("shopper-notes").innerHTML = `
      <p>${number.format(meta.n_rounds)} rounds sampled from ${number.format(meta.test_shoppers)} shoppers active in the test week. Each round pairs one purchased item with three unpurchased candidates from the same shortlist.</p>
      <p>Rounds are balanced across easy and hard cases (${percent(meta.ai_round_accuracy)} AI accuracy, ${percent(meta.pop_round_accuracy)} best-seller accuracy), so use the NDCG@10 benchmarks above to evaluate the model.</p>
      <p>Shoppers are anonymised sequentially; no customer ids are exported.${opener ? ` New visits begin on ${esc(lowerFirst(shopperName(opener)))}.` : ""}</p>`;
  }

  function renderExamples() {
    document.querySelectorAll("[data-example]").forEach((photo) => {
      const source = SOURCES.find(({ key }) => key === photo.dataset.example);
      const cards = state.rounds.flatMap((round) => round.candidates);
      const article = state.articles.get(source.example) || cards.find((card) => card.sources.includes(source.key));
      if (article) photo.innerHTML = garment(article, { hd: true, loading: "lazy" });
    });
  }

  function renderLegend() {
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

  function selectTab(tab) {
    settleReveal();
    dom.tabs.forEach((other) => {
      const selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      other.tabIndex = selected ? 0 : -1;
      byId(other.getAttribute("aria-controls")).hidden = !selected;
    });
    const hash = tab.id === "tab-model" ? "#model" : "#play";
    if (window.location.hash !== hash) window.history.replaceState(null, "", hash);
    window.scrollTo(0, 0);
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
    selectTab(window.location.hash === "#model" ? dom.tabs[1] : dom.tabs[0]);
  }

  function hasSeenOnboarding() {
    try {
      return window.localStorage.getItem(ONBOARD_KEY) === "1";
    } catch (error) {
      return false;
    }
  }

  function markOnboarded() {
    try {
      window.localStorage.setItem(ONBOARD_KEY, "1");
    } catch (error) {
      /* Private windows may refuse storage; the demo then runs again on the next visit. */
    }
    saveProgress();
  }

  function wireDrawers() {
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
      selectTab(dom.tabs[0]);
    });
    dom.helpReplay.addEventListener("click", () => {
      dom.help.close();
      state.demoDue = true;
      if (dom.play.hidden) selectTab(dom.tabs[0]);
      else offerDemo();
    });
    dom.demo.addEventListener("click", onDemoClick);
    dom.demo.addEventListener("close", onDemoClose);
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

  async function recommend(customerId, k) {
    const target = byId("api-result");
    target.innerHTML = '<p class="muted">Loading</p>';
    const started = performance.now();
    try {
      const body = await fetchJson(`recommend/${encodeURIComponent(customerId)}?k=${k}&include_timings=true`, API_TIMEOUT_MS * 4);
      const roundTripMs = performance.now() - started;
      const items = body.items
        .map((articleId) => {
          const article = state.articles.get(articleId);
          return article
            ? `<li><div class="photo">${garment(article, { loading: "lazy" })}</div><div><p>${esc(productTitle(article))}</p><p class="muted">${esc(colourLine(article))}</p><p class="muted">Art. no. ${esc(articleId)}</p></div></li>`
            : `<li><div class="photo"></div><div><p>Art. no. ${esc(articleId)}</p><p class="muted">Not one of the pieces in the game</p></div></li>`;
        })
        .join("");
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

  function wireApi() {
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

  // Capture phase, because load errors on images do not bubble.
  function onPhotoError(event) {
    const photo = event.target;
    if (!(photo instanceof HTMLImageElement) || !photo.dataset.articleId) return;
    if (downgradePhoto(photo)) return;
    const article = state.articles.get(photo.dataset.articleId);
    if (article) photo.outerHTML = drawing(article);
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
    state.rounds.forEach((round) => {
      [...round.history, ...round.candidates].forEach((article) => state.articles.set(article.article_id, article));
    });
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
    state.firstShopper = !hasSeenOnboarding();
    startDeal();
    state.demoDue = state.firstShopper && canDemo();
    offerDemo();
  }

  wireNetworkHint();
  wireTabs();
  wireDrawers();
  wireApi();
  dom.rail.addEventListener("click", onRailClick);
  dom.stage.addEventListener("click", onStageClick);
  dom.stage.addEventListener("change", onWhyChange);
  ["pointerdown", "focusin"].forEach((type) => {
    dom.stage.addEventListener(type, (event) => {
      if (event.target.closest("#why")) cancelAutoSort();
    });
  });
  document.addEventListener("keydown", onKeydown);
  document.addEventListener("error", onPhotoError, true);
  load();
})();
