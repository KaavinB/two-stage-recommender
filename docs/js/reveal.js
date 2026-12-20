// The three-beat reveal that tags a pick in the demo and in every round.

import { dom, phone, productAt, reducedMotion, state, TAGS } from "./state.js";

// The gaps before the AI's tag and before Bought. In a round the second is longer, because the
// eye has to reach the AI's card first. The demo is slower, because its colours are new.
export const ROUND_GAPS_MS = [260, 300];
export const DEMO_GAPS_MS = [360, 360];
const SNAP_MS = 160;
const SNAP_EASING = "cubic-bezier(0.2, 0, 0, 1)";
const SCORE_MS = 600;
const LANDING_GRACE_MS = 200;
const TAG_CLEARANCE = 8;
const TAG_ROOM = 60;

// Plays the beats of a reveal one after another, so each tag is read before the next arrives.
// Only the next beat ever has a timer, so landing or dropping the rest leaves nothing behind.
function playReveal(beats, gapsMs, instant) {
  if (instant || reducedMotion.matches) {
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

export function cancelReveal() {
  window.clearTimeout(state.reveal?.timer);
  state.reveal = null;
}

// Lands every tag still to come. Anything that leaves the four cards calls this first, so the
// bag, the drawers and the other tab never meet a round that is half told.
export function settleReveal() {
  if (!state.reveal) return;
  const { left } = state.reveal;
  endReveal();
  left.forEach((beat) => beat());
}

// A press this soon after the last tag was aimed at the reveal, not at what has just appeared.
export function hasJustLanded() {
  return performance.now() - state.landedAt < LANDING_GRACE_MS;
}

// Your pick, then the AI's, then the answer. A card that is both picks keeps the red frame, so
// the AI's tag never looks as if it replaced yours. An instant reveal lands every tag at once
// and still, for a round answered before a reload or a switch of mode.
export function revealTags(board, { you, ai, bought }, gapsMs, onLand, { instant = false } = {}) {
  const land = (tag, index, frame) => {
    const product = productAt(index, board);
    const labels = product.querySelector(".labels");
    if (frame) product.classList.add(frame);
    labels.insertAdjacentHTML("beforeend", TAGS[tag]);
    if (!instant) snap(labels.lastElementChild);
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
    instant,
  );
}

// Animated from here rather than by a class, because a CSS animation starts again whenever its
// element is re-rendered, sorted, or hidden and shown.
function snap(element) {
  if (reducedMotion.matches) return;
  element.animate([{ transform: "scale(1.3)" }, { transform: "none" }], { duration: SNAP_MS, easing: SNAP_EASING });
}

// The count is small and far from the cards, so it also turns the green of Bought and fades back.
export function tickCount(count) {
  if (reducedMotion.matches) return;
  const color = "var(--color-bought)";
  count.animate([{ transform: "scale(1.3)", color, easing: SNAP_EASING }, { transform: "none", color, offset: SNAP_MS / SCORE_MS }, {}], SCORE_MS);
}

// On a phone the verdict sticks to the bottom edge, where it can cover the tags. Tags sit on the
// foot of a photo, so passing the photos makes room for all four before any answer is given.
export function clearTagsOfDock(selector = ".label") {
  if (!phone.matches) return;
  const feet = Array.from(dom.stage.querySelectorAll(`.wall ${selector}`), (element) => element.getBoundingClientRect().bottom);
  const dockTop = window.innerHeight - dom.stage.querySelector(".dock").offsetHeight;
  const covered = Math.max(...feet) + TAG_CLEARANCE - dockTop;
  const above = Math.min(...feet) - TAG_ROOM;
  if (covered <= 0 && above >= 0) return;
  const { top } = dom.stage.querySelector(".wall").getBoundingClientRect();
  window.scrollBy({ top: covered > 0 ? Math.max(covered, top) : above, behavior: reducedMotion.matches ? "auto" : "smooth" });
}
