// The ranker's own reasons for each card: its TreeSHAP contributions, named in plain words and
// drawn as signed bars. game_data.json exports each card's strongest contributions as
// `shap: [{ feature, value }]`, in the log-odds of the ranker's score.
//
// Imports nothing, so the names can be checked against the ranker's feature list without a page.

export const FEATURE_LABELS = {
  tt_score: "Taste match score",
  tt_rank: "Taste match rank",
  src_two_tower: "Found by taste match",
  co_score: "Co-purchase score",
  co_rank: "Co-purchase rank",
  src_copurchase: "Found by co-purchase",
  src_repeat: "Bought in last 4 weeks",
  src_popular: "Weekly best seller",
  item_cnt_7d: "7-day sales",
  item_cnt_28d: "28-day sales",
  item_trend_7d_28d: "Recent sales trend",
  item_mean_price: "Average price",
  item_product_type_idx: "Product type",
  item_colour_group_idx: "Colour group",
  item_department_idx: "Department",
  cust_age_bucket: "Their age group",
  cust_cnt_28d: "Their 28-day buys",
  cust_cnt_365d: "Their 1-year buys",
  cust_mean_price: "Their usual price",
  cust_days_since_last: "Days since last order",
  cust_online_share: "Their online share",
  ci_buy_cnt: "Bought this piece before",
  ci_days_since_last: "Days since bought it",
  ci_same_product_code_cnt: "Same style in history",
  ci_same_product_type_cnt: "Same type in history",
  ci_same_colour_group_cnt: "Same colour in history",
};

const MINUS = "\u2212";

// A feature added to the ranker after this table still reads as words, never as snake_case.
export function featureLabel(feature) {
  if (Object.hasOwn(FEATURE_LABELS, feature)) return FEATURE_LABELS[feature];
  const words = String(feature).replace(/[^a-z0-9]+/gi, " ").trim().toLowerCase();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : "Other signal";
}

function drivers(card) {
  return (Array.isArray(card.shap) ? card.shap : []).filter((driver) => Number.isFinite(driver?.value) && driver.value !== 0);
}

// Every bar in a round shares one scale, so a long bar on one card outweighs a short one on another.
export function driverScale(cards) {
  return Math.max(0, ...cards.flatMap((card) => drivers(card).map((driver) => Math.abs(driver.value))));
}

function signed(value) {
  return `${value > 0 ? "+" : MINUS}${Math.abs(value).toFixed(2)}`;
}

// Empty when the card has no contributions, so the caller can leave the whole row out.
export function driversMarkup(card, scale) {
  const list = drivers(card);
  if (!list.length || !(scale > 0)) return "";
  const rows = list.map(({ feature, value }) => {
    const half = ((50 * Math.min(Math.abs(value), scale)) / scale).toFixed(1);
    return `
      <li class="${value > 0 ? "is-up" : "is-down"}">
        <span class="driver-name">${featureLabel(feature)}</span>
        <span class="driver-value">${signed(value)}</span>
        <span class="driver-bar" aria-hidden="true"><span style="width:${half}%"></span></span>
      </li>`;
  });
  return `<ol class="drivers">${rows.join("")}</ol>`;
}
