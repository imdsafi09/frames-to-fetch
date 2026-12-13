// Small UI helpers shared by the interactive tools.

/** ᴬT_B style symbol: sym("W", "T", "B") → <sup>W</sup>T<sub>B</sub>, sym("W","p") → ᵂp (bold). */
export function sym(pre, main, sub = "", { bold = false } = {}) {
  const m = bold ? `<b>${main}</b>` : `<i>${main}</i>`;
  return `<span class="sym"><sup>${pre}</sup>${m}${sub ? `<sub>${sub}</sub>` : ""}</span>`;
}

/**
 * Bracketed matrix as HTML. `cls(i, j)` may return a CSS class for a cell,
 * e.g. to colour the rotation block and translation column differently.
 */
export function matrix(M, { decimals = 2, cls = () => "" } = {}) {
  const rows = M.map(
    (row, i) => `<tr>${row.map((v, j) => `<td class="${cls(i, j)}">${num(v, decimals)}</td>`).join("")}</tr>`,
  ).join("");
  return `<span class="mat"><table>${rows}</table></span>`;
}

/** Column vector. */
export const vector = (v, opts = {}) => matrix(v.map((x) => [x]), opts);

/** Colour scheme for a 3×3 homogeneous transform: R block, t column, constant row. */
export const seCls = (i, j) => (i === 2 ? "h" : j === 2 ? "t" : "r");

/** Fixed-width number, with a proper minus sign and no "-0.00". */
export function num(v, d = 2) {
  let s = (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);
  return s.startsWith("-") ? `−${s.slice(1)}` : s;
}

/**
 * Labelled range slider.
 *   const s = slider(parent, { label: "θ", min: -180, max: 180, value: 30, unit: "°", onInput: v => … });
 *   s.set(45)  // updates the UI without firing onInput
 */
export function slider(parent, { label, min, max, step = 0.01, value = 0, unit = "", decimals = 2, onInput, color = "" }) {
  const row = document.createElement("label");
  row.className = "slider";
  row.innerHTML = `
    <span class="slider-label" ${color ? `style="color:${color}"` : ""}>${label}</span>
    <input type="range" min="${min}" max="${max}" step="${step}" value="${value}">
    <output></output>`;
  parent.appendChild(row);
  const input = row.querySelector("input");
  const out = row.querySelector("output");
  const show = () => (out.textContent = `${num(+input.value, decimals)}${unit}`);
  input.addEventListener("input", () => {
    show();
    onInput?.(+input.value);
  });
  show();
  return {
    el: row,
    get: () => +input.value,
    set(v) {
      input.value = v;
      show();
    },
  };
}

/** Tabs: returns a function to switch tab programmatically. */
export function tabs(container, names, onChange) {
  container.classList.add("tabs");
  container.setAttribute("role", "tablist");
  const buttons = names.map((name, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "tab");
    b.textContent = name;
    b.addEventListener("click", () => select(i));
    container.appendChild(b);
    return b;
  });
  function select(i) {
    buttons.forEach((b, j) => b.setAttribute("aria-selected", String(i === j)));
    onChange(i);
  }
  return select;
}

/** Button helper. */
export function button(parent, text, onClick, { primary = false } = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = primary ? "btn primary" : "btn";
  b.innerHTML = text;
  b.addEventListener("click", onClick);
  parent.appendChild(b);
  return b;
}

/** Segmented control: segmented(parent, ["A", "B"], 0, i => …) → { set(i) }. */
export function segmented(parent, options, value, onChange) {
  const wrap = document.createElement("span");
  wrap.className = "seg";
  const btns = options.map((label, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = label;
    b.addEventListener("click", () => {
      set(i);
      onChange(i);
    });
    wrap.appendChild(b);
    return b;
  });
  function set(i) {
    btns.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
  }
  set(value);
  parent.appendChild(wrap);
  return { set };
}

/** Checkbox helper. */
export function toggle(parent, label, value, onChange) {
  const row = document.createElement("label");
  row.className = "toggle";
  row.innerHTML = `<input type="checkbox" ${value ? "checked" : ""}><span>${label}</span>`;
  parent.appendChild(row);
  const input = row.querySelector("input");
  input.addEventListener("change", () => onChange(input.checked));
  return { get: () => input.checked, set: (v) => (input.checked = v) };
}

/** When embedded in a lesson page, tell the parent how tall the tool is. */
export function reportHeight(el = document.documentElement) {
  if (window.parent === window) return;
  const send = () => window.parent.postMessage({ type: "tool-height", height: el.scrollHeight }, "*");
  new ResizeObserver(send).observe(el);
  send();
}

/** requestAnimationFrame tween; returns a cancel function. */
export function animate(duration, onFrame, onDone) {
  let start = null, raf = 0, cancelled = false;
  const step = (t) => {
    if (cancelled) return;
    start ??= t;
    const k = Math.min(1, (t - start) / duration);
    onFrame(k);
    if (k < 1) raf = requestAnimationFrame(step);
    else onDone?.();
  };
  raf = requestAnimationFrame(step);
  return () => {
    cancelled = true;
    cancelAnimationFrame(raf);
  };
}
