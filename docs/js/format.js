// Turns catalogue rows into the titles, colours, prices, verdicts and photographs on screen.

import { boughtCard, SOURCES, state, TAGS, topCard } from "./state.js";

const HD_TIMEOUT_MS = 1800;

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

export const number = new Intl.NumberFormat("en-US");

export function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
}

function upperFirst(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function lowerFirst(text) {
  return KEEPS_CAPITAL.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1);
}

export function ordinal(n) {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th";
  return `${n}${suffix}`;
}

export function times(n) {
  return n === 1 ? "once" : n === 2 ? "twice" : `${n} times`;
}

// Catalogue names such as "Brentwood HW Mom Twill TRS" are internal; the description opens
// with the shop's own wording, so the title is that opening, cut before the details start.
export function productTitle(article) {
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

export function colourLine(article) {
  const pattern = article.graphical_appearance_name;
  if (!pattern || pattern === "Solid") return colourName(article);
  const word = PATTERN_WORDS[pattern] || pattern.toLowerCase();
  const alreadySaid = productTitle(article).toLowerCase().includes(word);
  return alreadySaid ? colourName(article) : `${colourName(article)}, ${word}`;
}

function wholeDollars(article) {
  return Math.round(Number((article.price_display || "").replace(/[^0-9.]/g, ""))) || 0;
}

export function priceLabel(article) {
  const price = wholeDollars(article);
  return price ? `$${number.format(price)}` : "";
}

export function shopperName(round) {
  return round.shopper.label.replace("#", "");
}

export function shopperNote(shopper) {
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

export function wireNetworkHint() {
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

export function watchHdPhotos(container) {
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

export function garment(article, { hd = false, loading = "eager" } = {}) {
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
  const garments = window.NWBGarments;
  return garments ? garments.render(article, state.nextUid) : "";
}

export function preloadRound(round) {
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

export function pieces(n) {
  return `${n} ${n === 1 ? "piece" : "pieces"}`;
}

export function bagTotal() {
  const total = state.results.reduce((sum, { round }) => sum + wholeDollars(boughtCard(round)), 0);
  return `${pieces(state.results.length)}, $${number.format(total)} in total`;
}

export function cardLabel(card, index, facts) {
  const action = state.choice === null ? "Pick" : "Details,";
  const parts = [`${action} piece ${index + 1} of 4: ${productTitle(card)}`, colourLine(card), priceLabel(card), ...facts];
  return parts.filter(Boolean).join(", ");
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

export function styleCode(article) {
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
export function nameAmongFour(card, round) {
  const title = shortTitle(card);
  const isShared = round.candidates.some((other) => other !== card && shortTitle(other) === title);
  return isShared ? `${colourName(card).toLowerCase()} ${title}` : title;
}

export function verdict(round, choice) {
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

export function labelsFor(card, isYourPick, isMissed = false) {
  return [isYourPick && TAGS.you, card.xgb_rank_in_round === 1 && TAGS.ai, card.is_purchased && TAGS.bought, isMissed && TAGS.missed]
    .filter(Boolean)
    .join("");
}

export function sourcesMarkup(card) {
  return SOURCES.filter((source) => card.sources.includes(source.key))
    .map((source) => {
      const rank = source.rank(card);
      return `<span data-source="${source.key}">${source.label}${rank ? `, ${ordinal(rank)}` : ""}</span>`;
    })
    .join("");
}

export function wardrobeNote(article, round) {
  if (round.history.some((item) => item.article_id === article.article_id)) return "They already have this piece";
  const sibling = round.history.find((item) => styleCode(item) === styleCode(article));
  if (sibling) return `They already have this style in ${colourName(sibling).toLowerCase()}`;
  const sameType = round.history.filter((item) => item.product_type_name === article.product_type_name).length;
  if (sameType) return `${sameType} of their ${round.history.length} recent pieces ${sameType === 1 ? "is" : "are"} the same type`;
  return "Nothing like it among their recent pieces";
}

// Capture phase, because load errors on images do not bubble.
export function onPhotoError(event) {
  const photo = event.target;
  if (!(photo instanceof HTMLImageElement) || !photo.dataset.articleId) return;
  if (downgradePhoto(photo)) return;
  const article = state.articles.get(photo.dataset.articleId);
  if (article) photo.outerHTML = drawing(article);
}
