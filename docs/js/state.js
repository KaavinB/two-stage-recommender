// The game's state, the page elements every module uses, and the saved progress. Imports nothing,
// so every other module can import it.

const DEAL_SIZE = 8;
const PROGRESS_KEY = "nwb-progress-v1";
const ONBOARD_KEY = "nwb-onboarded-v3";

export const OPENING_ROUND_ID = 27;

// An invented shopper built from real photographs. None of these pieces is ever one of the four
// in a real round, so the demo gives nothing away.
export const DEMO = {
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
export const DEMO_IDS = [...DEMO.history, ...DEMO.pieces].map(({ id }) => id);

export const TAGS = {
  bought: '<span class="label label-bought">Bought</span>',
  you: '<span class="label label-you">Your pick</span>',
  ai: '<span class="label label-ai">AI pick</span>',
  missed: '<span class="label">Missed</span>',
};

export const SOURCES = [
  { key: "two_tower", label: "You may also like", rank: (card) => card.signals.tt_rank, example: "0706016003" },
  { key: "copurchase", label: "Others also bought", rank: (card) => card.signals.co_rank, example: "0751471038" },
  { key: "repeat", label: "Buy it again", rank: () => null, example: "0863646003" },
  { key: "popular", label: "Best sellers", rank: (card) => card.pop_rank_overall, example: "0896169005" },
];

export const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
export const phone = window.matchMedia("(max-width: 599px)");

export const state = {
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

export const byId = (id) => document.getElementById(id);
export const dom = {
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

export function readProgress(total) {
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

export function saveProgress() {
  try {
    window.localStorage.setItem(PROGRESS_KEY, JSON.stringify({ total: state.rounds.length, order: state.order, cursor: state.cursor }));
  } catch (error) {
    /* Private windows may refuse storage; the game then forgets which shoppers were seen. */
  }
}

// New players open on a shopper with a clear clue. The few shoppers who own a piece from the
// demo come last, so the tartan is not back on screen straight away.
export function openingOrder() {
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
export function drawDeal() {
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

export function currentRound() {
  return state.rounds[state.deal[state.position]];
}

export function dealFinished() {
  return state.deal.length > 0 && state.position >= state.deal.length;
}

export function boughtCard(round) {
  return round.candidates.find((card) => card.is_purchased);
}

export function topCard(round, rankField) {
  return round.candidates.find((card) => card[rankField] === 1);
}

export function countOf(key) {
  return state.results.filter((result) => result[key]).length;
}

export function productAt(index, wall = dom.stage) {
  return wall.querySelector(`.product[data-index="${index}"]`);
}

export function cancelAutoSort() {
  window.clearTimeout(state.autoSortTimer);
}

export function hasSeenOnboarding() {
  try {
    return window.localStorage.getItem(ONBOARD_KEY) === "1";
  } catch (error) {
    return false;
  }
}

export function markOnboarded() {
  try {
    window.localStorage.setItem(ONBOARD_KEY, "1");
  } catch (error) {
    /* Private windows may refuse storage; the demo then runs again on the next visit. */
  }
  saveProgress();
}
