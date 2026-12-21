// The game's state, the page elements every module uses, and the saved progress. Imports only the
// Daily 8 arithmetic, which touches no page, so every other module can import it.

import { dailyIds, localDate } from "./daily.js";

const DEAL_SIZE = 8;
const PROGRESS_KEY = "nwb-progress-v2";
const ONBOARD_KEY = "nwb-onboarded-v3";
const MODE_KEY = "nwb-mode-v1";
const DEAL_KEYS = { free: "nwb-deal-free-v2", daily: "nwb-deal-daily-v2" };

export const MODES = [
  { key: "free", label: "Free play" },
  { key: "daily", label: "Daily 8" },
];

export const OPENING_ROUND_ID = 40;

// An invented shopper built from real photographs. The exporter sends these pieces in
// extra_articles and never deals one in a real round (DEMO_ARTICLE_IDS in
// evaluation/export_game_data.py), so the demo gives nothing away.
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
  roundIndex: new Map(),
  mode: "free",
  dailyDate: "",
  parked: { free: null, daily: null },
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
  copiedTimer: 0,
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

// Storage can be refused, full, or hold text from an older version, so reading never throws.
function readSaved(key) {
  try {
    return JSON.parse(window.localStorage.getItem(key) || "null");
  } catch (error) {
    return null;
  }
}

export function readProgress(total) {
  const saved = readSaved(PROGRESS_KEY);
  const valid =
    saved &&
    saved.total === total &&
    Number.isInteger(saved.cursor) &&
    Array.isArray(saved.order) &&
    saved.order.length > 0 &&
    saved.order.every((i) => Number.isInteger(i) && i >= 0 && i < total);
  return valid ? saved : null;
}

export function readMode() {
  const saved = readSaved(MODE_KEY);
  return MODES.some(({ key }) => key === saved) ? saved : "free";
}

function roundIds() {
  return state.rounds.map((round) => round.round_id);
}

export function indexRounds() {
  state.roundIndex = new Map(state.rounds.map((round, i) => [round.round_id, i]));
}

export function resultFor(round, choice) {
  const bought = boughtCard(round);
  return {
    round,
    choice,
    you: round.candidates[choice] === bought,
    recommender: topCard(round, "xgb_rank_in_round") === bought,
    popular: topCard(round, "pop_rank_in_round") === bought,
  };
}

// Rounds are saved by id rather than by place in the file, so a rebuilt file cannot quietly swap
// one shopper for another. A saved deal that does not fit together in every part is dropped.
export function readDeal(mode) {
  const saved = readSaved(DEAL_KEYS[mode]);
  if (!saved || typeof saved !== "object") return null;
  const { deal, position, results, choice } = saved;
  const size = Math.min(DEAL_SIZE, state.rounds.length);
  if (!Array.isArray(deal) || deal.length !== size || !Array.isArray(results)) return null;
  const indices = deal.map((id) => state.roundIndex.get(id));
  if (indices.some((i) => i === undefined) || new Set(indices).size !== size) return null;
  if (mode === "daily") {
    const today = localDate();
    if (saved.date !== today || dailyIds(roundIds(), today, size).some((id, i) => id !== deal[i])) return null;
  }
  if (!Number.isInteger(position) || position < 0 || position > size) return null;
  const answered = choice !== null;
  if (answered && !(Number.isInteger(choice) && position < size)) return null;
  if (results.length !== position + (answered ? 1 : 0)) return null;
  const fits = (result, i) =>
    Boolean(result) &&
    result.round_id === deal[i] &&
    Number.isInteger(result.choice) &&
    result.choice >= 0 &&
    result.choice < state.rounds[indices[i]].candidates.length;
  if (!results.every(fits) || (answered && results[position].choice !== choice)) return null;
  return {
    deal: indices,
    position,
    results: results.map((result, i) => resultFor(state.rounds[indices[i]], result.choice)),
    choice,
    date: mode === "daily" ? saved.date : "",
  };
}

function write(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch (error) {
    /* Private windows may refuse storage; the game then starts afresh on the next visit. */
  }
}

// Nothing is written until the demo is behind a first visit, so reloading halfway through it
// opens on the same shopper with the demo over it, and does not use up the opening shoppers.
export function saveGame() {
  if (!hasSeenOnboarding()) return;
  const deal = {
    deal: state.deal.map((i) => state.rounds[i].round_id),
    position: state.position,
    results: state.results.map(({ round, choice }) => ({ round_id: round.round_id, choice })),
    choice: state.choice,
  };
  if (state.mode === "daily") deal.date = state.dailyDate;
  write(PROGRESS_KEY, { total: state.rounds.length, order: state.order, cursor: state.cursor });
  write(MODE_KEY, state.mode);
  write(DEAL_KEYS[state.mode], deal);
}

// Keeps the mode being left in memory too, so switching back works where storage does not.
export function parkDeal() {
  const { deal, position, results, choice } = state;
  state.parked[state.mode] = { deal, position, results, choice, date: state.mode === "daily" ? state.dailyDate : "" };
}

// The deal a mode was left on, unless it is a Daily 8 from an earlier date.
export function unparkDeal(mode) {
  const parked = state.parked[mode] || readDeal(mode);
  state.parked[mode] = null;
  if (!parked || (mode === "daily" && parked.date !== localDate())) return null;
  return parked;
}

export function dailyDeal() {
  state.dailyDate = localDate();
  return dailyIds(roundIds(), state.dailyDate, DEAL_SIZE).map((id) => state.roundIndex.get(id));
}

export function dailyIsStale() {
  return state.mode === "daily" && state.dailyDate !== localDate();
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

// Free play walks through a shuffled order of every round, so a player meets each shopper once
// before any comes back.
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
  saveGame();
}
