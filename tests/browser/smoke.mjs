/*
  Cross-browser smoke tests of the docs/ site in Chromium, Firefox and WebKit.

  An in-process server serves docs/ at /, and again at /live/ and /legacy/ with a mock of the
  serving API beside the page: /live/ answers like a current bundle, with item_details, and
  /legacy/ like a bundle built before item metadata existed. The page makes every request
  relative to itself, so the path alone decides which API it meets and no model is needed.

  Every scenario also fails on any console error, uncaught page error, HTTP error response or
  request that leaves 127.0.0.1.

  Usage: node smoke.mjs [--browser chromium|firefox|webkit|all]
*/

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { chromium, firefox, webkit } from "playwright";

const DOCS = fileURLToPath(new URL("../../docs/", import.meta.url));
const ENGINES = { chromium, firefox, webkit };
const MEDIA_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".woff2": "font/woff2",
  ".txt": "text/plain; charset=utf-8",
};
const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost"]);
const IN_PAGE_PROTOCOLS = new Set(["data:", "blob:", "about:"]);

const GAME = JSON.parse(readFileSync(resolve(DOCS, "game_data.json"), "utf-8"));
const PHOTOS = new Set(JSON.parse(readFileSync(resolve(DOCS, "images/manifest.json"), "utf-8")));
const SITE_URL = /<meta property="og:url" content="([^"]+)"/.exec(readFileSync(resolve(DOCS, "index.html"), "utf-8"))[1];

const DESKTOP = { width: 1280, height: 720 };
const DEMO_VIEWPORTS = [
  { width: 1440, height: 720 },
  { width: 1280, height: 720 },
  { width: 375, height: 812 },
  { width: 320, height: 568 },
  { width: 812, height: 375 },
  { width: 667, height: 375 },
];
const WHY_VIEWPORTS = [
  { width: 1440, height: 720 },
  { width: 1024, height: 768 },
  { width: 375, height: 812 },
  { width: 320, height: 568 },
];
const SMALLEST_PHONE = { width: 320, height: 568 };

const ONBOARDED = { name: "nwb-onboarded-v3", value: "1" };
const OPENING_SHOPPER = "Shopper 140";
const OPENING_ROUND = GAME.rounds.find((round) => round.round_id === 40);
// The opening shopper's purchase is also the AI's pick, so picking any other piece misses and
// leaves the remaining two losing.
const OPENING_BOUGHT = OPENING_ROUND.candidates.findIndex((card) => card.is_purchased);
const OPENING_MISS = OPENING_BOUGHT === 0 ? 1 : 0;
const PIECES = [0, 1, 2, 3];
const OPENING_LOSERS = PIECES.filter((i) => i !== OPENING_BOUGHT && i !== OPENING_MISS);
const DEAL_SIZE = 8;
const COPY_FAILED = "Could not copy automatically. Copy the text below.";
// A press this soon after the last tag lands is taken as aimed at the reveal and ignored.
const LANDING_GRACE_MS = 200;
// The reveal waits 260 to 360 ms between beats; timers never fire early, so a beat that comes
// sooner than this after the last was not held back by a timer.
const MIN_BEAT_GAP_MS = 150;
const RAW_FEATURES = new Set(GAME.rounds.flatMap((round) => round.candidates.flatMap((card) => card.shap.map(({ feature }) => feature))));

const CUSTOMERS = { warm: ["warm-customer-1", "warm-customer-2"], cold_start: ["new-customer-1"] };
const TIMINGS_MS = {
  lookup_history: 0.12,
  user_tower: 0.85,
  faiss_search: 0.41,
  blend_candidates: 0.2,
  build_features: 1.3,
  rank_and_sort: 0.9,
  total: 3.78,
};
const STEP_NAMES = ["Look up history", "User tower", "FAISS search", "Blend candidates", "Build 26 features", "XGBoost rank", "Total"];

// Catalogue pieces that are in no round and have no photograph, each with the title, price and
// drawing the page should make of it.
const CATALOGUE = [
  {
    detail: {
      article_id: "0108775015", prod_name: "Strap top", product_type_name: "Vest top",
      colour_group_name: "Black", graphical_appearance_name: "Solid",
      department_name: "Jersey Basic", index_group_name: "Ladieswear",
      detail_desc: "Jersey top with narrow shoulder straps.", price_display: "$8.99",
    },
    shows: { title: "Jersey top", price: "$9", shape: "vesttop" },
  },
  {
    detail: {
      article_id: "0110065001", prod_name: "OP T-shirt (Idro)", product_type_name: "Bra",
      colour_group_name: "White", graphical_appearance_name: "Solid",
      department_name: "Clean Lingerie", index_group_name: "Ladieswear",
      detail_desc: "Microfibre T-shirt bra with underwired, moulded, lightly padded cups.", price_display: "$22.99",
    },
    shows: { title: "Microfibre T-shirt bra", price: "$23", shape: "bra" },
  },
  {
    detail: {
      article_id: "0111586001", prod_name: "Shape Up 2p Tights", product_type_name: "Underwear Tights",
      colour_group_name: "Black", graphical_appearance_name: "Solid",
      department_name: "Tights basic", index_group_name: "Ladieswear",
      detail_desc: "Tights with an elasticated waist.", price_display: "$9.99",
    },
    shows: { title: "2-pack tights", price: "$10", shape: "leggings" },
  },
  {
    detail: {
      article_id: "0123173001", prod_name: "Fleece hoodie", product_type_name: "Hoodie",
      colour_group_name: "Grey", graphical_appearance_name: "Melange",
      department_name: "Divided Basics", index_group_name: "Divided",
      detail_desc: "Top in sweatshirt fabric with a lined hood.", price_display: "$24.99",
    },
    shows: { title: "Top in sweatshirt fabric", price: "$25", shape: "hoodie" },
  },
  {
    detail: {
      article_id: "0126589006", prod_name: "Slim fit chinos", product_type_name: "Trousers",
      colour_group_name: "Beige", graphical_appearance_name: "Solid",
      department_name: "Trousers", index_group_name: "Menswear",
      detail_desc: "Chinos in washed cotton twill with a zip fly and button.", price_display: "$29.99",
    },
    shows: { title: "Chinos in washed cotton twill", price: "$30", shape: "trousers" },
  },
  {
    detail: {
      article_id: "0145872043", prod_name: "Ankle socks", product_type_name: "Socks",
      colour_group_name: "White", graphical_appearance_name: "Stripe",
      department_name: "Socks", index_group_name: "Menswear",
      detail_desc: "Fine-knit ankle socks with ribbed tops.", price_display: "$4.99",
    },
    shows: { title: "Fine-knit ankle socks", price: "$5", shape: "socks" },
  },
  {
    detail: {
      article_id: "0156231001", prod_name: "Wrap dress", product_type_name: "Dress",
      colour_group_name: "Dark Blue", graphical_appearance_name: "All over pattern",
      department_name: "Womens Casual", index_group_name: "Ladieswear",
      detail_desc: "Calf-length dress with a wrapover front.", price_display: "$34.99",
    },
    shows: { title: "Calf-length dress", price: "$35", shape: "dress" },
  },
  {
    detail: {
      article_id: "0158340001", prod_name: "Denim jacket", product_type_name: "Jacket",
      colour_group_name: "Blue", graphical_appearance_name: "Denim",
      department_name: "Divided Selected", index_group_name: "Divided",
      detail_desc: "Jacket in washed denim with a collar and buttons down the front.", price_display: "$39.99",
    },
    shows: { title: "Jacket in washed denim", price: "$40", shape: "jacket" },
  },
  {
    detail: {
      article_id: "0179123001", prod_name: "Rib jumper", product_type_name: "Sweater",
      colour_group_name: "Dark Red", graphical_appearance_name: "Solid",
      department_name: "Knitwear", index_group_name: "Ladieswear",
      detail_desc: "Rib-knit jumper with dropped shoulders.", price_display: "$19.99",
    },
    shows: { title: "Rib-knit jumper", price: "$20", shape: "sweater" },
  },
  {
    // The API leaves out a field the bundle does not know, so this piece has no price.
    detail: {
      article_id: "0189616006", prod_name: "Canvas trainers", product_type_name: "Sneakers",
      colour_group_name: "White", graphical_appearance_name: "Solid",
      department_name: "Shoes", index_group_name: "Menswear",
      detail_desc: "Trainers in cotton canvas with lacing at the front.",
    },
    shows: { title: "Trainers in cotton canvas", price: null, shape: "sneaker" },
  },
];
// A piece the game shows, for the legacy API: the page has its own copy of it.
const IN_GAME_ID = OPENING_ROUND.candidates.find((card) => card.is_purchased).article_id;
const API_MODES = new Map([
  ["live", { metadata: true, items: CATALOGUE.map(({ detail }) => detail.article_id) }],
  ["legacy", { metadata: false, items: [IN_GAME_ID, ...CATALOGUE.map(({ detail }) => detail.article_id)] }],
]);

function apiBody(mode, path, query) {
  if (path === "/health") return { status: "ok" };
  if (path === "/customers/sample") return CUSTOMERS;
  const match = /^\/recommend\/([^/]+)$/.exec(path);
  if (!match) return null;
  const customerId = decodeURIComponent(match[1]);
  const items = mode.items.slice(0, Number(query.get("k") || 10));
  const body = { customer_id: customerId, items, source: CUSTOMERS.warm.includes(customerId) ? "ranked" : "popular" };
  if (query.get("include_timings") === "true") body.timings_ms = TIMINGS_MS;
  if (mode.metadata && query.get("include_metadata") === "true") {
    body.item_details = items.map((id) => CATALOGUE.find(({ detail }) => detail.article_id === id).detail);
  }
  return body;
}

function send(response, status, type, body) {
  response.writeHead(status, { "Content-Type": type, "Content-Length": Buffer.byteLength(body) });
  response.end(body);
}

async function handle(request, response) {
  if (request.method !== "GET") {
    send(response, 405, "text/plain", "Method not allowed");
    return;
  }
  const url = new URL(request.url, "http://127.0.0.1");
  const [, first, ...rest] = url.pathname.split("/");
  const mode = API_MODES.get(first);
  if (mode && !rest.length) {
    response.writeHead(301, { Location: `/${first}/` });
    response.end();
    return;
  }
  const path = mode ? `/${rest.join("/")}` : url.pathname;
  const body = mode && apiBody(mode, path, url.searchParams);
  if (body) {
    send(response, 200, "application/json", JSON.stringify(body));
    return;
  }
  let file;
  try {
    file = resolve(DOCS, `.${decodeURIComponent(path === "/" ? "/index.html" : path)}`);
  } catch (error) {
    send(response, 400, "text/plain", "Bad request");
    return;
  }
  const type = MEDIA_TYPES[extname(file)];
  if (!file.startsWith(DOCS) || !type) {
    send(response, 404, "text/plain", "Not found");
    return;
  }
  try {
    send(response, 200, type, await readFile(file));
  } catch (error) {
    send(response, 404, "text/plain", "Not found");
  }
}

// Runs in every page before its own scripts: logs each animation, transition and timer the page
// starts, and when the last reveal tag landed.
function instrument() {
  const describe = (node) => `${node.localName}${Array.from(node.classList, (name) => `.${name}`).join("")}`;
  const isTag = (node) => node.classList.contains("label") || Boolean(node.closest(".labels"));
  const log = { animations: [], transitions: [], timers: 0, lastLabelAt: -Infinity };
  Object.defineProperty(window, "__smoke", { value: log });
  const animate = Element.prototype.animate;
  Element.prototype.animate = function (...args) {
    log.animations.push({ kind: "script", target: describe(this), tag: isTag(this) });
    return animate.apply(this, args);
  };
  window.addEventListener(
    "animationstart",
    (event) => log.animations.push({ kind: "css", target: describe(event.target), tag: isTag(event.target) }),
    true,
  );
  window.addEventListener(
    "transitionrun",
    (event) => log.transitions.push({ property: event.propertyName, target: describe(event.target), inGame: Boolean(event.target.closest("#stage, #rail")) }),
    true,
  );
  const setTimeout = window.setTimeout;
  window.setTimeout = function (...args) {
    log.timers += 1;
    return setTimeout.apply(this, args);
  };
  new MutationObserver((records) => {
    const landed = records.some((record) => Array.from(record.addedNodes).some((node) => node instanceof Element && node.classList.contains("label")));
    if (landed) log.lastLabelAt = performance.now();
  }).observe(document, { childList: true, subtree: true });
}

class Checks {
  count = 0;

  ok(value, message) {
    this.count += 1;
    assert.ok(value, message);
  }

  equal(actual, expected, message) {
    this.count += 1;
    assert.equal(actual, expected, message);
  }

  deepEqual(actual, expected, message) {
    this.count += 1;
    assert.deepEqual(actual, expected, message);
  }

  match(actual, pattern, message) {
    this.count += 1;
    assert.match(actual, pattern, message);
  }
}

function watch(context, problems) {
  context.on("page", (page) => {
    page.on("console", (message) => {
      if (message.type() === "error") problems.push(`console.error: ${message.text()}`);
    });
    page.on("pageerror", (error) => problems.push(`pageerror: ${error.message}`));
  });
  context.on("request", (request) => {
    const { protocol, hostname } = new URL(request.url());
    if (!IN_PAGE_PROTOCOLS.has(protocol) && !LOCAL_HOSTS.has(hostname)) problems.push(`external request: ${request.url()}`);
  });
  context.on("response", (response) => {
    if (response.status() >= 400) problems.push(`HTTP ${response.status()}: ${response.url()}`);
  });
}

async function openPage(run, { path = "/", viewport = DESKTOP, onboarded = false, reducedMotion = "no-preference", init = [] } = {}) {
  const context = await run.browser.newContext({
    viewport,
    reducedMotion,
    timezoneId: "UTC",
    locale: "en-GB",
    storageState: onboarded ? { cookies: [], origins: [{ origin: run.origin, localStorage: [ONBOARDED] }] } : undefined,
  });
  run.contexts.push(context);
  watch(context, run.problems);
  await context.addInitScript(instrument);
  for (const script of init) await context.addInitScript(script);
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  await page.goto(`${run.origin}${path}`);
  await page.waitForSelector("#rail .shopper", { state: "attached" });
  // Archivo swaps in when it arrives, so nothing is measured until it has.
  await page.evaluate(() => document.fonts.ready);
  return page;
}

const size = ({ width, height }) => `${width}x${height}`;

const settled = (page) => page.waitForFunction(() => document.getAnimations().every((animation) => animation.playState !== "running"));

const afterLanding = (page) => page.waitForFunction((grace) => performance.now() - window.__smoke.lastLabelAt > grace, LANDING_GRACE_MS);

const shopper = (page) => page.textContent("#rail .shopper");

const bagCount = (page) => page.textContent("#bag-count");

const score = (page) =>
  page.$$eval("#stage .status div", (rows) => Object.fromEntries(rows.map((row) => [row.querySelector("dt").textContent, row.querySelector("dd").textContent])));

const verdict = (page) => page.$eval("#stage .verdict-copy", (copy) => copy.textContent.trim());

// The tags on each of the four cards, in dealt order.
const wallTags = (page, wall = "#stage .wall") =>
  page.$$eval(`${wall} .product`, (products) =>
    products
      .map((product) => [Number(product.dataset.index), Array.from(product.querySelectorAll(".labels .label"), (label) => label.textContent)])
      .sort(([a], [b]) => a - b)
      .map(([, tags]) => tags),
  );

const isDemoOpen = (page) => page.$eval("#demo-dialog", (dialog) => dialog.open);

// Logs each tag as it lands, with what the board and the losing photos looked like right then.
function watchReveal(page, wall, losers) {
  return page.evaluate(
    ({ wall, losers }) => {
      const board = document.querySelector(wall);
      const photo = (index) => board.querySelector(`.product[data-index="${index}"] .photo > :is(img, svg)`);
      const beats = [];
      window.__beats = beats;
      new MutationObserver((records) => {
        records.forEach((record) =>
          record.addedNodes.forEach((node) => {
            if (!(node instanceof Element) || !node.classList.contains("label")) return;
            beats.push({
              tag: node.textContent,
              index: Number(node.closest(".product").dataset.index),
              at: performance.now(),
              revealed: (board.closest(".board") || board).classList.contains("is-revealed"),
              losers: losers.map((index) => ({ opacity: getComputedStyle(photo(index)).opacity, moving: photo(index).getAnimations().length })),
              keyRows: document.querySelectorAll("#demo-key .is-known").length,
            });
          }),
        );
      }).observe(board, { childList: true, subtree: true });
    },
    { wall, losers },
  );
}

const beatGaps = (beats) => beats.slice(1).map((beat, i) => Math.round(beat.at - beats[i].at));

// Whether every tag on a card sits inside it and clear of the others.
const tagsFit = (page, index) =>
  page.$eval(`#stage .product[data-index="${index}"]`, (product) => {
    const card = product.querySelector(".card").getBoundingClientRect();
    const tags = Array.from(product.querySelectorAll(".labels .label"), (label) => label.getBoundingClientRect());
    const inside = tags.every((tag) => tag.left >= card.left - 0.5 && tag.right <= card.right + 0.5 && tag.top >= card.top - 0.5 && tag.bottom <= card.bottom + 0.5);
    const apart = tags.every((a, i) => tags.slice(i + 1).every((b) => a.right <= b.left + 0.5 || b.right <= a.left + 0.5 || a.bottom <= b.top + 0.5 || b.bottom <= a.top + 0.5));
    return { count: tags.length, inside, apart };
  });

async function expectDemoFits(t, page, when) {
  const fit = await page.evaluate(() => {
    const dialog = document.getElementById("demo-dialog");
    const inView = (element) => {
      const box = element.getBoundingClientRect();
      return box.top >= 0 && box.left >= 0 && box.bottom <= window.innerHeight && box.right <= window.innerWidth;
    };
    const parts = dialog.querySelectorAll(".demo-head, #demo-history li, #demo-wall .product, #demo-key, #demo-start:not([hidden])");
    return {
      height: [dialog.scrollHeight, dialog.clientHeight],
      width: [dialog.scrollWidth, dialog.clientWidth],
      inView: inView(dialog),
      partsOutOfView: Array.from(parts).filter((part) => !inView(part)).length,
    };
  });
  t.equal(fit.height[0], fit.height[1], `the demo has no vertical scroll ${when}`);
  t.equal(fit.width[0], fit.width[1], `the demo has no horizontal scroll ${when}`);
  t.ok(fit.inView, `the demo sits inside the viewport ${when}`);
  t.equal(fit.partsOutOfView, 0, `every part of the demo is in view ${when}`);
}

async function quickDemo(t, run) {
  const page = await openPage(run, { viewport: DEMO_VIEWPORTS[0] });
  await page.waitForSelector("#demo-dialog[open]");
  await settled(page);
  t.equal(await shopper(page), OPENING_SHOPPER, "a first visit opens the demo over the opening shopper");
  t.equal(await page.evaluate(() => localStorage.length), 0, "nothing is saved before the demo is done");

  for (const viewport of DEMO_VIEWPORTS) {
    await page.setViewportSize(viewport);
    await settled(page);
    await expectDemoFits(t, page, `when it opens at ${size(viewport)}`);
  }

  await page.setViewportSize(DESKTOP);
  await watchReveal(page, "#demo-wall", []);
  await page.click('#demo-wall .product[data-index="2"] .card-pick');
  await page.waitForSelector("#demo-start:not([hidden])");
  const beats = await page.evaluate(() => window.__beats);
  t.deepEqual(
    beats.map(({ tag, index }) => [tag, index]),
    [
      ["Your pick", 2],
      ["AI pick", 0],
      ["Bought", 1],
    ],
    "the demo tags your pick, then the AI's, then the purchase",
  );
  t.ok(beatGaps(beats).every((gap) => gap >= MIN_BEAT_GAP_MS), `each demo beat waits for the last (gaps ${beatGaps(beats)} ms)`);
  t.deepEqual(beats.map(({ keyRows }) => keyRows), [1, 2, 3], "each tag fills its row of the Key as it lands");
  t.deepEqual(
    await page.$$eval("#demo-key [data-tag]", (rows) => rows.map((row) => [row.dataset.tag, row.querySelector(".demo-answer").textContent])),
    [
      ["you", "Bee socks"],
      ["ai", "Sausage socks"],
      ["bought", "Tartan shirt dress"],
    ],
    "the Key names each tagged piece",
  );
  t.equal(await page.textContent("#demo-verdict"), "Missed. They bought the tartan dress.", "the demo gives its verdict");
  t.equal(await page.textContent("#demo-start"), "Start playing", "the demo offers to start playing");
  t.ok(await page.isHidden("#demo-skip"), "Skip goes once the demo is answered");

  await settled(page);
  for (const viewport of DEMO_VIEWPORTS) {
    await page.setViewportSize(viewport);
    await settled(page);
    await expectDemoFits(t, page, `once answered at ${size(viewport)}`);
  }

  await page.setViewportSize(DESKTOP);
  await page.reload();
  await page.waitForSelector("#demo-dialog[open]");
  t.equal(await shopper(page), OPENING_SHOPPER, "a reload mid-demo keeps the opening shopper");
  t.deepEqual(await wallTags(page, "#demo-wall"), [[], [], []], "a reload mid-demo starts the demo again");
  t.equal(await page.evaluate(() => localStorage.length), 0, "a reload mid-demo still saves nothing");

  await settled(page);
  await page.click('#demo-wall .product[data-index="1"] .card-pick');
  await page.waitForSelector("#demo-start:not([hidden])");
  await afterLanding(page);
  await page.click("#demo-start");
  await page.waitForSelector("#demo-dialog", { state: "hidden" });
  await settled(page);
  const uncovered = await page.evaluate(() =>
    ["#rail .shopper", "#stage h1"].every((selector) => {
      const element = document.querySelector(selector);
      const box = element.getBoundingClientRect();
      return element.contains(document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2));
    }),
  );
  t.ok(uncovered, "closing the demo uncovers the shopper and the question");
  t.equal(await page.evaluate(() => document.activeElement.matches("#stage h1")), true, "focus lands on the question");
  t.equal(await page.evaluate((key) => localStorage.getItem(key), ONBOARDED.name), ONBOARDED.value, "the demo is remembered as seen");

  await page.click('header [data-open="help"]');
  await page.waitForSelector("#help-replay");
  const game = () => page.evaluate(() => [document.getElementById("rail").innerHTML, document.getElementById("stage").innerHTML]);
  const before = await game();
  await page.click("#help-replay");
  await page.waitForSelector("#demo-dialog[open]");
  await settled(page);
  t.ok(await page.isHidden("#help-drawer"), "Replay the demo closes Help");
  t.deepEqual(await wallTags(page, "#demo-wall"), [[], [], []], "the replayed demo starts unanswered");
  t.ok(await page.isVisible("#demo-skip"), "the replayed demo can be skipped");
  t.deepEqual(await game(), before, "the replayed demo opens over the game without touching it");
  await page.click("#demo-skip");
  await page.waitForSelector("#demo-dialog", { state: "hidden" });
  t.deepEqual(await game(), before, "skipping the replayed demo leaves the game as it was");
}

async function threeBeatReveal(t, run) {
  const page = await openPage(run, { onboarded: true });
  t.equal(await shopper(page), OPENING_SHOPPER, "a returning player starts on the opening shopper");
  t.equal(await isDemoOpen(page), false, "a returning player meets no demo");

  await watchReveal(page, "#stage .wall", OPENING_LOSERS);
  await page.click(`#stage .product[data-index="${OPENING_MISS}"] .card-pick`);
  await page.waitForSelector('[data-action="next"]');
  await settled(page);
  const beats = await page.evaluate(() => window.__beats);
  t.deepEqual(
    beats.map(({ tag, index }) => [tag, index]),
    [
      ["Your pick", OPENING_MISS],
      ["AI pick", OPENING_BOUGHT],
      ["Bought", OPENING_BOUGHT],
    ],
    "a round tags your pick, then the AI's, then the purchase",
  );
  t.ok(beatGaps(beats).every((gap) => gap >= MIN_BEAT_GAP_MS), `each beat waits for the last (gaps ${beatGaps(beats)} ms)`);
  t.deepEqual(
    beats.map(({ revealed, losers }) => [revealed, losers.every(({ opacity, moving }) => opacity === "1" && moving === 0)]),
    [
      [false, true],
      [false, true],
      [true, false],
    ],
    "the losing photos stay bright and still until the purchase is shown, then start to fade",
  );
  t.deepEqual(
    await page.$$eval("#stage .product", (products) =>
      products.map((product) => [Number(product.dataset.index), getComputedStyle(product.querySelector(".photo > :is(img, svg)")).opacity]).sort(([a], [b]) => a - b),
    ),
    PIECES.map((i) => [i, i === OPENING_BOUGHT ? "1" : i === OPENING_MISS ? "0.85" : "0.3"]),
    "once settled the losing photos fade and the pick stays near full",
  );
  t.deepEqual(
    await wallTags(page),
    PIECES.map((i) => (i === OPENING_BOUGHT ? ["AI pick", "Bought"] : i === OPENING_MISS ? ["Your pick"] : [])),
    "the AI's pick carries both of its tags",
  );
  t.deepEqual(await tagsFit(page, OPENING_BOUGHT), { count: 2, inside: true, apart: true }, "two tags on one card sit inside it without overlapping");
  t.deepEqual(await score(page), { Shopper: "1 of 8", You: "0", AI: "1" }, "the score counts the AI's hit");
  t.equal(await bagCount(page), "1", "the bag counts the answered shopper");
  t.equal(await page.getAttribute("#bag-button", "aria-label"), "Your bag, 1 piece", "the bag button names its count");
  t.match(await verdict(page), /^The AI got it/, "the verdict says who got it");

  await afterLanding(page);
  await page.click('[data-action="next"]');
  t.equal((await score(page)).Shopper, "2 of 8", "Next shopper deals the second shopper");
  t.ok((await shopper(page)) !== OPENING_SHOPPER, "the second shopper is someone new");
  const fastForward = await page.evaluate(() => {
    const tags = () => Array.from(document.querySelectorAll("#stage .wall .label"), (label) => label.textContent).sort();
    document.querySelector('#stage .product[data-index="0"] .card-pick').click();
    const first = tags();
    document.querySelector("#stage .question").click();
    return { first, after: tags(), next: Boolean(document.querySelector('[data-action="next"]')) };
  });
  t.deepEqual(fastForward.first, ["Your pick"], "a pick lands only its own tag at first");
  t.deepEqual(fastForward.after, ["AI pick", "Bought", "Your pick"], "a press during the reveal lands every tag at once");
  t.ok(fastForward.next, "a fast-forwarded reveal offers the next shopper");
  await settled(page);
  t.deepEqual(
    await page.$$eval("#stage .wall .label", (labels) => labels.map((label) => label.textContent).sort()),
    ["AI pick", "Bought", "Your pick"],
    "no beat lands again after a fast-forward",
  );
  const tags = await wallTags(page);
  const youHit = tags[0].includes("Bought");
  const aiHit = tags.some((cardTags) => cardTags.includes("AI pick") && cardTags.includes("Bought"));
  t.deepEqual(await score(page), { Shopper: "2 of 8", You: String(Number(youHit)), AI: String(1 + Number(aiHit)) }, "the score follows the second round's tags");
  t.equal(await bagCount(page), "2", "the bag counts both shoppers");

  const calm = await openPage(run, { onboarded: true, reducedMotion: "reduce" });
  const counts = () => calm.evaluate(() => ({ timers: window.__smoke.timers, animations: window.__smoke.animations.length }));
  const before = await counts();
  await calm.click(`#stage .product[data-index="${OPENING_BOUGHT}"] .card-pick`);
  const after = await counts();
  t.deepEqual(
    await wallTags(calm),
    PIECES.map((i) => (i === OPENING_BOUGHT ? ["Your pick", "AI pick", "Bought"] : [])),
    "with reduced motion every tag lands with the pick",
  );
  t.equal(after.timers - before.timers, 0, "with reduced motion the reveal sets no timer");
  t.equal(after.animations - before.animations, 0, "with reduced motion nothing animates");
  t.equal(await calm.evaluate(() => document.getAnimations().length), 0, "with reduced motion no transition runs");
  t.ok(await calm.isVisible('[data-action="next"]'), "with reduced motion the next shopper is offered at once");
  t.deepEqual(await score(calm), { Shopper: "1 of 8", You: "1", AI: "1" }, "with reduced motion the score updates at once");
  for (const viewport of [DESKTOP, SMALLEST_PHONE]) {
    await calm.setViewportSize(viewport);
    t.deepEqual(await tagsFit(calm, OPENING_BOUGHT), { count: 3, inside: true, apart: true }, `three tags on one card fit at ${size(viewport)}`);
  }
}

// Every row of Score drivers: its text, and its bar measured against the bar's track.
const driverRows = (page) =>
  page.$$eval("#stage .product", (products) =>
    products.flatMap((product) =>
      Array.from(product.querySelectorAll(".drivers li"), (row, place) => {
        const track = row.querySelector(".driver-bar").getBoundingClientRect();
        const fill = row.querySelector(".driver-bar span").getBoundingClientRect();
        return {
          card: Number(product.dataset.index),
          place,
          name: row.querySelector(".driver-name").textContent,
          value: row.querySelector(".driver-value").textContent,
          up: row.classList.contains("is-up"),
          centre: track.left + track.width / 2,
          half: track.width / 2,
          fill: { left: fill.left, right: fill.right, width: fill.width },
        };
      }),
    ),
  );

async function seeWhy(t, run) {
  const page = await openPage(run, { onboarded: true, viewport: WHY_VIEWPORTS[0] });
  await page.keyboard.press("1");
  await page.waitForSelector('[data-action="why"]');
  await settled(page);
  await afterLanding(page);
  await page.click('[data-action="why"]');
  await page.waitForSelector("#why:not([hidden])");
  t.deepEqual(
    await page.$$eval("#stage .metrics", (lists) => lists.map((list) => !list.hidden && Array.from(list.querySelectorAll("dt"), (term) => term.textContent).includes("Score drivers"))),
    [true, true, true, true],
    "See why shows Score drivers on all four cards",
  );

  const contributions = OPENING_ROUND.candidates.map((card) => card.shap.filter(({ value }) => value !== 0));
  const largest = Math.max(...contributions.flat().map(({ value }) => Math.abs(value)));
  const rows = await driverRows(page);
  t.equal(rows.length, contributions.flat().length, "every nonzero contribution has a row");
  t.deepEqual(
    rows.filter(({ name }) => RAW_FEATURES.has(name) || /_/.test(name) || !/^[A-Z0-9]/.test(name)).map(({ name }) => name),
    [],
    "every driver is named in plain words, never in snake_case",
  );
  t.deepEqual(
    rows.map(({ value, up }) => [value, up]),
    rows.map(({ card, place }) => {
      const expected = contributions[card][place].value;
      return [`${expected > 0 ? "+" : "\u2212"}${Math.abs(expected).toFixed(2)}`, expected > 0];
    }),
    "every driver shows its signed contribution and points its bar that way",
  );

  for (const viewport of WHY_VIEWPORTS) {
    await page.setViewportSize(viewport);
    await settled(page);
    const overflow = await page.evaluate(() => {
      const root = document.documentElement;
      // Headless Chromium hides its scrollbars yet still reserves the gutter that html's
      // scrollbar-gutter: stable asks for (15px on Linux), so root.clientWidth can be wider than
      // the page is laid out; body.clientWidth is the laid-out width.
      const width = Math.min(root.clientWidth, document.body.clientWidth);
      const parts = document.querySelectorAll("#stage .drivers li, #stage .driver-name, #stage .driver-value");
      return {
        page: { scrollWidth: root.scrollWidth, clientWidth: root.clientWidth, bodyClientWidth: document.body.clientWidth, width },
        spills: Array.from(parts, (element) => {
          const box = element.getBoundingClientRect();
          return {
            card: Number(element.closest(".product").dataset.index),
            row: element.closest("li").querySelector(".driver-name").textContent,
            part: element.localName === "li" ? "row" : element.className,
            scrollWidth: element.scrollWidth,
            clientWidth: element.clientWidth,
            left: box.left,
            right: box.right,
          };
        }).filter(({ scrollWidth, clientWidth, left, right }) => scrollWidth > clientWidth || left < 0 || right > width),
      };
    });
    t.equal(overflow.page.scrollWidth, overflow.page.width, `the page does not scroll sideways at ${size(viewport)}: ${JSON.stringify(overflow.page)}`);
    t.deepEqual(overflow.spills, [], `no driver row spills at ${size(viewport)}`);
    const misdrawn = (await driverRows(page)).filter(({ card, place, up, centre, half, fill }) => {
      const length = (half * Math.abs(contributions[card][place].value)) / largest;
      const start = up ? fill.left : fill.right;
      return Math.abs(fill.width - length) > 1 || Math.abs(start - centre) > 1;
    });
    t.deepEqual(misdrawn, [], `every bar grows from the centre in proportion to one shared scale at ${size(viewport)}`);
  }

  await page.setViewportSize(WHY_VIEWPORTS[0]);
  await settled(page);
  const tags = await wallTags(page);
  await page.evaluate(() => {
    window.__smoke.animations.length = 0;
  });
  await page.locator('#why input[name="source"]:not(:disabled)').first().uncheck();
  t.ok((await wallTags(page)).flat().includes("Missed"), "unticking a list marks the pieces it alone found");
  await page.getByRole("radio", { name: "AI rank" }).check();
  t.ok(
    await page.$eval("#stage .wall .product", (product) => Array.from(product.querySelectorAll(".label"), (label) => label.textContent).includes("AI pick")),
    "sorting by AI rank puts the AI's pick first",
  );
  await page.getByRole("radio", { name: "Best sellers" }).check();
  await page.click('[data-action="reset-why"]');
  await settled(page);
  const animations = await page.evaluate(() => window.__smoke.animations);
  t.ok(
    animations.some(({ target }) => target.startsWith("li.product")),
    "sorting slides the cards, so the animation log is listening",
  );
  t.deepEqual(
    animations.filter(({ tag }) => tag),
    [],
    "filtering and sorting never replay a tag's pop",
  );
  t.deepEqual(await wallTags(page), tags, "Reset puts every tag back as it was");
}

// Picks a piece in each of the deal's shoppers and moves on to the bag, returning each shopper
// and whether you and the AI got it.
async function playDeal(page) {
  const rounds = [];
  for (let i = 0; i < DEAL_SIZE; i += 1) {
    const name = await shopper(page);
    await page.keyboard.press(String((i % 4) + 1));
    await page.waitForSelector('[data-action="next"]');
    const tags = await wallTags(page);
    rounds.push({
      shopper: name,
      you: tags[i % 4].includes("Bought"),
      ai: tags.some((cardTags) => cardTags.includes("AI pick") && cardTags.includes("Bought")),
    });
    await page.click('[data-action="next"]');
  }
  await page.waitForSelector(".bag-page h1");
  return rounds;
}

const summary = (page) =>
  page.$$eval(".summary dl > div", (rows) => Object.fromEntries(rows.map((row) => [row.querySelector("dt").textContent, row.querySelector("dd").textContent])));

function expectResultText(t, text, rounds, scores, when) {
  const squares = (key) => rounds.map((round) => (round[key] ? "\u25A0" : "\u25A1")).join("");
  const hits = (key) => rounds.filter((round) => round[key]).length;
  const lines = text.split("\n");
  t.equal(lines.length, 5, `${when}: the result has five lines`);
  t.equal(lines[0], `Next Week's Bag (Daily ${new Date().toISOString().slice(0, 10)})`, `${when}: the result names the Daily 8 and its date`);
  t.equal(lines[1], `You  ${squares("you")}  ${hits("you")}/8`, `${when}: your row marks each shopper you got`);
  t.equal(lines[2], `AI   ${squares("ai")}  ${hits("ai")}/8`, `${when}: the AI's row marks each shopper it got`);
  t.match(lines[3], new RegExp(`^Best sellers +${scores["Best sellers"].replace(" of ", "/")}$`), `${when}: the result gives the best sellers' score`);
  t.equal(new Set(lines.slice(1, 4).map((line) => line.length)).size, 1, `${when}: the scores line up`);
  t.equal(lines[4], `${SITE_URL}#daily`, `${when}: the result links straight to the Daily 8`);
}

function spyOnClipboard() {
  window.__copied = [];
  if (!navigator.clipboard) return;
  const write = navigator.clipboard.writeText.bind(navigator.clipboard);
  navigator.clipboard.writeText = (text) => {
    window.__copied.push(text);
    return write(text);
  };
}

function refuseClipboard() {
  if (navigator.clipboard) navigator.clipboard.writeText = () => Promise.reject(new DOMException("Clipboard refused", "NotAllowedError"));
  document.execCommand = () => false;
}

async function dailyAndReload(t, run) {
  const page = await openPage(run, { onboarded: true });
  await page.keyboard.press(String(OPENING_BOUGHT + 1));
  await page.waitForSelector('[data-action="next"]');
  await settled(page);
  await afterLanding(page);
  await page.click('[data-action="next"]');
  const freeShopper = await shopper(page);
  const freeScore = await score(page);
  t.deepEqual(freeScore, { Shopper: "2 of 8", You: "1", AI: "1" }, "Free play moves on with the first answer scored");

  const hash = (target) => target.evaluate(() => window.location.hash);
  t.equal(await hash(page), "#play", "Free play shows as #play");
  await page.getByRole("radio", { name: "Daily 8" }).check();
  const dailyShopper = await shopper(page);
  t.equal(await hash(page), "#daily", "switching to Daily 8 sets #daily");
  t.deepEqual(await score(page), { Shopper: "1 of 8", You: "0", AI: "0" }, "Daily 8 starts its own deal");
  t.equal(await bagCount(page), "0", "Daily 8 keeps its own bag");

  const afterReload = async () => {
    await page.mouse.move(0, 0);
    await page.reload();
    await page.waitForSelector("#rail .shopper", { state: "attached" });
    await settled(page);
    return page.evaluate(() => ({
      animations: window.__smoke.animations,
      transitions: window.__smoke.transitions.filter(({ inGame }) => inGame),
    }));
  };
  let motion = await afterReload();
  t.equal(await shopper(page), dailyShopper, "a reload before answering keeps the shopper");
  t.ok(await page.isChecked('input[name="mode"][value="daily"]'), "a reload keeps Daily 8");
  t.deepEqual(await score(page), { Shopper: "1 of 8", You: "0", AI: "0" }, "a reload before answering keeps the score");
  t.deepEqual(await wallTags(page), [[], [], [], []], "a reload before answering shows no tags");
  t.deepEqual(motion, { animations: [], transitions: [] }, "a reload before answering animates nothing");

  await page.keyboard.press("1");
  await page.waitForSelector('[data-action="next"]');
  await settled(page);
  const answered = { tags: await wallTags(page), score: await score(page), verdict: await verdict(page), bag: await bagCount(page) };
  motion = await afterReload();
  t.equal(await shopper(page), dailyShopper, "a reload after answering keeps the shopper");
  t.deepEqual(
    { tags: await wallTags(page), score: await score(page), verdict: await verdict(page), bag: await bagCount(page) },
    answered,
    "a reload after answering restores the tags, score, verdict and bag",
  );
  t.ok(await page.$eval("#stage .board", (board) => board.classList.contains("is-revealed")), "a reload after answering shows the round settled");
  t.ok(await page.isVisible('[data-action="next"]'), "a reload after answering offers the next shopper");
  t.deepEqual(motion, { animations: [], transitions: [] }, "a reload after answering replays no animation");

  await page.getByRole("radio", { name: "Free play" }).check();
  t.equal(await shopper(page), freeShopper, "switching back to Free play returns to its shopper");
  t.equal(await hash(page), "#play", "switching back to Free play sets #play");
  t.deepEqual(await score(page), freeScore, "Free play keeps its score across a switch and a reload");
  t.equal(await bagCount(page), "1", "Free play keeps its bag");
  t.deepEqual(await wallTags(page), [[], [], [], []], "Free play's open shopper is still unanswered");
  await page.getByRole("radio", { name: "Daily 8" }).check();
  t.equal(await shopper(page), dailyShopper, "switching to Daily 8 again returns to its shopper");
  t.deepEqual(await wallTags(page), answered.tags, "Daily 8's answered shopper comes back settled");
  await page.click("#tab-model");
  t.equal(await hash(page), "#model", "The model shows as #model");
  await page.click("#tab-play");
  t.equal(await hash(page), "#daily", "coming back to Play in Daily 8 restores #daily");

  const copier = await openPage(run, {
    onboarded: true,
    reducedMotion: "reduce",
    init: [spyOnClipboard],
  });
  if (run.name === "chromium") await copier.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await copier.getByRole("radio", { name: "Daily 8" }).check();
  const dealt = await playDeal(copier);
  t.equal(dealt[0].shopper, dailyShopper, "every context deals the same first Daily 8 shopper");
  t.equal(new Set(dealt.map((round) => round.shopper)).size, DEAL_SIZE, "a Daily 8 deals eight different shoppers");
  t.equal(await copier.textContent(".bag-page h1"), "Your bag", "the eighth answer opens the bag");
  const scores = await summary(copier);
  t.equal(scores.You, `${dealt.filter((round) => round.you).length} of 8`, "the bag scores you");
  t.equal(scores.AI, `${dealt.filter((round) => round.ai).length} of 8`, "the bag scores the AI");
  await copier.click('[data-action="copy-result"]');
  await copier.waitForFunction(() => document.getElementById("copy-status").textContent !== "");
  t.equal(await copier.textContent("#copy-status"), "Copied", "Copy result reports the copy");
  t.equal(await copier.textContent('[data-action="copy-result"]'), "Copied", "the button confirms the copy");
  t.ok(await copier.isHidden("#copy-fallback"), "a successful copy shows no fallback");
  const copied = await copier.evaluate(() => window.__copied);
  t.equal(copied.length, 1, "Copy result writes to the clipboard once");
  expectResultText(t, copied[0], dealt, scores, "copied");

  // The copied link opens in a fresh load, on a player whose last mode was Free play mid-deal.
  const link = new URL(copied[0].split("\n").at(-1));
  await page.getByRole("radio", { name: "Free play" }).check();
  await page.goto("about:blank");
  await page.goto(`${run.origin}/${link.hash}`);
  await page.waitForSelector("#rail .shopper", { state: "attached" });
  await settled(page);
  t.equal(await shopper(page), dailyShopper, "the copied link opens on today's Daily 8");
  t.ok(await page.isChecked('input[name="mode"][value="daily"]'), "the copied link checks Daily 8");
  t.equal(await hash(page), "#daily", "the copied link keeps #daily");
  t.equal(await isDemoOpen(page), false, "the copied link opens no demo for a returning player");
  t.deepEqual(await wallTags(page), answered.tags, "the copied link restores today's answered shopper");
  await page.getByRole("radio", { name: "Free play" }).check();
  t.equal(await shopper(page), freeShopper, "Free play is still on its shopper after the copied link");
  t.deepEqual(await score(page), freeScore, "Free play keeps its score after the copied link");
  t.equal(await hash(page), "#play", "Free play after the copied link sets #play");

  await page.click("#tab-model");
  await page.evaluate(() => {
    window.location.hash = "#daily";
  });
  await page.waitForSelector("#view-play", { state: "visible" });
  t.equal(await shopper(page), dailyShopper, "changing the hash to #daily from The model opens the Daily 8");
  t.ok(await page.isChecked('input[name="mode"][value="daily"]'), "changing the hash to #daily checks Daily 8");
  t.equal(await page.getAttribute("#tab-play", "aria-selected"), "true", "changing the hash to #daily selects Play");

  const firstVisit = await openPage(run, { path: "/#daily" });
  await firstVisit.waitForSelector("#demo-dialog[open]");
  await settled(firstVisit);
  t.equal(await shopper(firstVisit), dailyShopper, "a first visit to #daily opens the demo over today's Daily 8");
  t.ok(await firstVisit.isChecked('input[name="mode"][value="daily"]'), "a first visit to #daily checks Daily 8");
  t.equal(await hash(firstVisit), "#daily", "a first visit to #daily keeps #daily");
  t.equal(await firstVisit.evaluate(() => localStorage.length), 0, "a first visit to #daily saves nothing before the demo is done");
  await firstVisit.reload();
  await firstVisit.waitForSelector("#demo-dialog[open]");
  await settled(firstVisit);
  t.equal(await shopper(firstVisit), dailyShopper, "a reload mid-demo on #daily keeps today's Daily 8");
  t.equal(await hash(firstVisit), "#daily", "a reload mid-demo keeps #daily");
  t.equal(await firstVisit.evaluate(() => localStorage.length), 0, "a reload mid-demo on #daily still saves nothing");
  await firstVisit.click("#demo-skip");
  await firstVisit.waitForSelector("#demo-dialog", { state: "hidden" });
  await settled(firstVisit);
  t.equal(await shopper(firstVisit), dailyShopper, "skipping the demo uncovers today's Daily 8");
  t.deepEqual(await score(firstVisit), { Shopper: "1 of 8", You: "0", AI: "0" }, "today's Daily 8 is ready to play");
  t.equal(await hash(firstVisit), "#daily", "skipping the demo keeps #daily");
  await firstVisit.getByRole("radio", { name: "Free play" }).check();
  t.equal(await shopper(firstVisit), OPENING_SHOPPER, "Free play after a first visit to #daily starts on the opening shopper");
  t.equal(await hash(firstVisit), "#play", "Free play after a first visit to #daily sets #play");

  const refused = await openPage(run, {
    onboarded: true,
    reducedMotion: "reduce",
    viewport: SMALLEST_PHONE,
    init: [refuseClipboard],
  });
  await refused.getByRole("radio", { name: "Daily 8" }).check();
  const again = await playDeal(refused);
  t.deepEqual(
    again.map((round) => round.shopper),
    dealt.map((round) => round.shopper),
    "two fresh visits on the same date deal the same eight shoppers",
  );
  await refused.click('[data-action="copy-result"]');
  await refused.waitForSelector("#copy-fallback:not([hidden])");
  t.equal(await refused.textContent("#copy-status"), COPY_FAILED, "a refused copy is announced");
  t.equal(await refused.textContent("#copy-fallback p"), COPY_FAILED, "a refused copy says so on screen");
  t.equal(await refused.textContent('[data-action="copy-result"]'), "Copy result", "a refused copy does not claim success");
  const field = await refused.$eval("#copy-text", (area) => ({
    value: area.value,
    readOnly: area.readOnly,
    focused: document.activeElement === area,
    selection: [area.selectionStart, area.selectionEnd],
    scroll: [area.scrollHeight - area.clientHeight, area.scrollWidth - area.clientWidth],
  }));
  t.ok(field.readOnly, "the fallback text is read-only");
  t.ok(field.focused, "the fallback text takes focus");
  t.deepEqual(field.selection, [0, field.value.length], "the fallback text is selected whole");
  t.deepEqual(field.scroll, [0, 0], `the fallback text shows every line without scrolling at ${size(SMALLEST_PHONE)}`);
  expectResultText(t, field.value, again, await summary(refused), "fallback");

  // Every engine here sizes the text to fit by itself, so an older one is stood in for: one that
  // sizes the box by its rows and does not know field-sizing.
  await refused.evaluate(() => {
    const supports = CSS.supports.bind(CSS);
    CSS.supports = (...query) => !String(query[0]).startsWith("field-sizing") && supports(...query);
    document.head.insertAdjacentHTML("beforeend", "<style>.copy-fallback textarea { field-sizing: fixed !important; }</style>");
    document.getElementById("copy-text").value = "";
  });
  await refused.click('[data-action="copy-result"]');
  await refused.waitForFunction(() => document.getElementById("copy-text").value !== "");
  t.deepEqual(
    await refused.$eval("#copy-text", (area) => [area.scrollHeight - area.clientHeight, area.scrollWidth - area.clientWidth]),
    [0, 0],
    `without field-sizing the fallback text still shows every line at ${size(SMALLEST_PHONE)}`,
  );
}

async function modelAndApi(t, run) {
  const page = await openPage(run, { path: "/live/#model" });
  const api = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (/^\/live\/(?:health|customers|recommend)/.test(url.pathname)) api.push(url);
  });
  t.equal(await isDemoOpen(page), false, "#model opens The model without the demo");
  t.ok(await page.isVisible("#view-model"), "#model shows The model");
  t.ok(await page.isHidden("#view-play"), "#model hides the game");
  t.equal(await page.getAttribute("#tab-model", "aria-selected"), "true", "#model selects its tab");

  await page.click("#developers > summary");
  await page.waitForSelector("#api-samples [data-customer]");
  t.equal(await page.textContent("#api-status"), "Connected to the live model.", "For developers finds the live model");
  t.deepEqual(
    api.map((url) => `${url.pathname}${url.search}`),
    ["/live/health", "/live/customers/sample?limit=6"],
    "For developers asks for health and then sample customers",
  );
  t.deepEqual(
    await page.$$eval("#api-samples [data-customer]", (buttons) => buttons.map((button) => button.textContent)),
    [...CUSTOMERS.warm, ...CUSTOMERS.cold_start],
    "every sample customer can be tried",
  );

  await page.click(`#api-samples [data-customer="${CUSTOMERS.warm[0]}"]`);
  await page.waitForSelector("#api-result .bag-lines li");
  const call = api.at(-1);
  t.equal(call.pathname, `/live/recommend/${CUSTOMERS.warm[0]}`, "a sample customer is sent to recommend");
  t.deepEqual(
    Object.fromEntries(call.searchParams),
    { k: "10", include_timings: "true", include_metadata: "true" },
    "the request asks for timings and item metadata",
  );
  t.equal(await page.textContent("#api-result > p"), "10 pieces ranked for this customer.", "the result says how it was ranked");
  t.deepEqual(await page.$$eval("#api-result .bars dt", (terms) => terms.map((term) => term.textContent)), STEP_NAMES, "every step's time is drawn");
  const items = await page.$$eval("#api-result .bag-lines li", (lines) =>
    lines.map((line) => ({
      bare: line.classList.contains("is-bare"),
      title: line.querySelector(":scope > div:last-child > p").textContent,
      price: line.querySelector(".strong")?.textContent ?? null,
      shape: line.querySelector(".photo svg")?.dataset.shape ?? null,
      lines: Array.from(line.querySelectorAll(".muted"), (muted) => muted.textContent),
    })),
  );
  t.deepEqual(
    items.map(({ title, price, shape }) => ({ title, price, shape })),
    CATALOGUE.map(({ shows }) => shows),
    "each catalogue piece gets its shop title, whole-dollar price and drawing",
  );
  t.deepEqual(items.filter(({ bare }) => bare), [], "no catalogue piece with metadata is left bare");
  t.ok(
    items.every(({ lines }, i) => lines.includes(CATALOGUE[i].detail.department_name) && lines.includes(`Art. no. ${CATALOGUE[i].detail.article_id}`)),
    "each catalogue piece names its department and article number",
  );
  const emptyPhotos = () =>
    page.$$eval("#api-result .photo", (photos) =>
      photos.filter((photo) => {
        const picture = photo.querySelector(":scope > :is(img, svg)");
        const box = picture?.getBoundingClientRect();
        return !box || box.width === 0 || box.height === 0 || (picture.localName === "svg" && picture.querySelectorAll("path").length === 0);
      }).length,
    );
  t.equal(await emptyPhotos(), 0, "no catalogue piece is drawn as an empty box");

  await page.click("#tab-play");
  await page.waitForSelector("#demo-dialog[open]");
  t.equal(await shopper(page), OPENING_SHOPPER, "a first visitor who came for The model meets the demo on Play");

  const legacy = await openPage(run, { path: "/legacy/#model", onboarded: true });
  const legacyApi = [];
  legacy.on("request", (request) => {
    const url = new URL(request.url());
    if (url.pathname.startsWith("/legacy/recommend/")) legacyApi.push(url);
  });
  await legacy.click("#developers > summary");
  await legacy.waitForSelector("#api-samples [data-customer]");
  await legacy.fill("#customer-id", CUSTOMERS.cold_start[0]);
  await legacy.selectOption("#k", "5");
  await legacy.click('#api-form [type="submit"]');
  await legacy.waitForSelector("#api-result .bag-lines li");
  t.deepEqual(
    Object.fromEntries(legacyApi.at(-1).searchParams),
    { k: "5", include_timings: "true", include_metadata: "true" },
    "the form sends the chosen number of pieces",
  );
  t.equal(
    await legacy.textContent("#api-result > p"),
    "5 pieces from last week's best sellers, because this id has no past orders.",
    "a customer without orders is told the list is best sellers",
  );
  const gameTitle = await legacy.$eval(`#stage .product[data-index="${OPENING_ROUND.candidates.findIndex((card) => card.article_id === IN_GAME_ID)}"] .card-title`, (title) => title.textContent);
  const fallback = await legacy.$$eval("#api-result .bag-lines li", (lines) =>
    lines.map((line) => ({
      bare: line.classList.contains("is-bare"),
      photo: line.querySelector(".photo > :is(img, svg)")?.localName ?? null,
      text: Array.from(line.querySelectorAll("p"), (p) => p.textContent),
    })),
  );
  const [ownPiece, ...unknownPieces] = fallback;
  t.deepEqual([ownPiece.bare, ownPiece.photo], [false, "img"], "without item_details a piece from the game still shows its photo");
  t.equal(ownPiece.text[0], gameTitle, "without item_details a piece from the game keeps its game title");
  t.ok(ownPiece.text.includes(`Art. no. ${IN_GAME_ID}`), "without item_details a piece from the game keeps its article number");
  t.deepEqual(
    unknownPieces,
    CATALOGUE.slice(0, 4).map(({ detail }) => ({ bare: true, photo: null, text: [`Art. no. ${detail.article_id}`, "Not one of the pieces in the game"] })),
    "without item_details an unknown piece is listed by article number alone",
  );
  t.equal(
    await legacy.$$eval("#api-result .photo", (photos) => photos.filter((photo) => !photo.querySelector(":scope > :is(img, svg)")).length),
    0,
    "without item_details no empty box is drawn",
  );
}

const SCENARIOS = [
  { name: "First-visit Quick Demo", run: quickDemo },
  { name: "Three-beat reveal", run: threeBeatReveal },
  { name: "See why and Score drivers", run: seeWhy },
  { name: "Daily 8, reloads and Copy result", run: dailyAndReload },
  { name: "The model and the live API explorer", run: modelAndApi },
];

async function runScenario(browser, name, origin, scenario) {
  const run = { browser, name, origin, contexts: [], problems: [] };
  const t = new Checks();
  const started = performance.now();
  let error = null;
  try {
    await scenario.run(t, run);
  } catch (caught) {
    error = caught;
  }
  await Promise.all(run.contexts.map((context) => context.close().catch(() => {})));
  if (!error) {
    try {
      t.deepEqual(run.problems, [], "no console error, page error, HTTP error or external request");
    } catch (caught) {
      error = caught;
    }
  }
  return { checks: t.count, seconds: (performance.now() - started) / 1000, error, problems: run.problems };
}

async function main() {
  const { values } = parseArgs({ options: { browser: { type: "string", default: "chromium" } } });
  const names = values.browser === "all" ? Object.keys(ENGINES) : [values.browser];
  if (!names.every((name) => name in ENGINES)) {
    console.error(`Unknown browser "${values.browser}". Use chromium, firefox, webkit or all.`);
    process.exitCode = 2;
    return;
  }
  const inGame = new Set(
    [...GAME.extra_articles, ...GAME.rounds.flatMap((round) => [...round.history, ...round.candidates])].map(({ article_id }) => article_id),
  );
  for (const { detail } of CATALOGUE) {
    assert.ok(!inGame.has(detail.article_id) && !PHOTOS.has(detail.article_id), `mock piece ${detail.article_id} must be outside the game`);
  }

  const server = createServer((request, response) => {
    handle(request, response).catch((error) => send(response, 500, "text/plain", String(error)));
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  const origin = `http://127.0.0.1:${server.address().port}`;

  const totals = [];
  try {
    for (const name of names) {
      const browser = await ENGINES[name].launch();
      console.log(`\n${name} ${browser.version()}`);
      let checks = 0;
      let failed = 0;
      for (const scenario of SCENARIOS) {
        const result = await runScenario(browser, name, origin, scenario);
        checks += result.checks;
        const timing = `${result.checks} checks, ${result.seconds.toFixed(1)}s`;
        if (result.error) {
          failed += 1;
          console.log(`  FAIL ${scenario.name} (${timing})`);
          console.log(`       ${String(result.error.message).split("\n").join("\n       ")}`);
          result.problems.forEach((problem) => console.log(`       ${problem}`));
        } else {
          console.log(`  ok   ${scenario.name} (${timing})`);
        }
      }
      await browser.close();
      totals.push({ name, checks, failed });
      console.log(`  ${SCENARIOS.length - failed} of ${SCENARIOS.length} scenarios passed, ${checks} checks`);
    }
  } finally {
    server.close();
  }
  const failed = totals.reduce((sum, { failed: count }) => sum + count, 0);
  console.log(`\n${totals.map(({ name, checks, failed: count }) => `${name}: ${count ? `${count} failed` : "passed"} (${checks} checks)`).join(", ")}`);
  if (failed) process.exitCode = 1;
}

await main();
