// The text Copy result puts on the clipboard, and the copying itself. Imports nothing and only
// reaches for the page when asked to copy, so the text can be checked in Node.

const TITLE = "Next Week's Bag";
const HIT = "\u25A0";
const MISS = "\u25A1";
const LABEL_WIDTH = 5;

// One square per shopper in the order they were dealt, filled where the pick was right. A Daily 8
// links straight to the Daily 8, so whoever opens it plays the same eight shoppers.
export function resultText(results, { date = null, url }) {
  const base = url.split("#")[0];
  const total = results.length;
  const score = (hits) => `${hits}/${total}`;
  const row = (label, key) => {
    const squares = results.map((result) => (result[key] ? HIT : MISS)).join("");
    return `${label.padEnd(LABEL_WIDTH)}${squares}  ${score(results.filter((result) => result[key]).length)}`;
  };
  const popular = results.filter((result) => result.popular).length;
  return [
    date ? `${TITLE} (Daily ${date})` : TITLE,
    row("You", "you"),
    row("AI", "recommender"),
    `${"Best sellers".padEnd(LABEL_WIDTH + total + 2)}${score(popular)}`,
    date ? `${base}#daily` : base,
  ].join("\n");
}

// The off-screen field execCommand copies from needs focus, so focus is handed back after.
function copyBySelection(text) {
  const focused = document.activeElement;
  const field = document.createElement("textarea");
  field.className = "copy-buffer";
  field.value = text;
  field.setAttribute("readonly", "");
  document.body.append(field);
  field.select();
  try {
    return document.execCommand("copy");
  } catch (error) {
    return false;
  } finally {
    field.remove();
    if (focused instanceof HTMLElement) focused.focus({ preventScroll: true });
  }
}

// Resolves to whether the text reached the clipboard. The Clipboard API is tried first and
// execCommand second; a caller told false must offer the text to copy by hand.
export async function copyText(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (error) {
      return copyBySelection(text);
    }
  }
  return copyBySelection(text);
}
