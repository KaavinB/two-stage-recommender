// The Daily 8: the same eight shoppers, in the same order, for everyone on the same calendar
// date. Imports nothing and touches no page, so it runs the same in a browser and in Node.

// The visitor's own calendar date, so the deal turns over at their midnight.
export function localDate(now = new Date()) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

// 32-bit FNV-1a over the UTF-16 code units, which for a YYYY-MM-DD date are its ASCII bytes.
export function fnv1a(text) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Sorted first, so the deal depends on which rounds exist and not on the order they were exported.
export function dailyIds(ids, date, size) {
  const pool = ids.slice().sort((a, b) => a - b);
  const random = mulberry32(fnv1a(date));
  const count = Math.min(size, pool.length);
  for (let i = 0; i < count; i += 1) {
    const j = i + Math.floor(random() * (pool.length - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, count);
}
