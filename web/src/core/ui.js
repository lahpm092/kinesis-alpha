// Shared DOM builders. Every scene draws its furniture from here so that a
// table in Capital and a table in Leaderboard are the same table.

export function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'html') n.innerHTML = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(n.style, v);
    else if (k.startsWith('on') && typeof v === 'function') n.addEventListener(k.slice(2), v);
    else if (k === 'data' && typeof v === 'object')
      for (const [dk, dv] of Object.entries(v)) n.dataset[dk] = dv;
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}

export const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); return n; };

export function panel(title, right, body, attrs = {}) {
  return el('div', { class: 'panel', ...attrs },
    el('div', { class: 'panel-head' },
      el('span', { text: title }),
      right ? (right instanceof Node ? right : el('span', { text: right })) : null),
    el('div', { class: 'panel-body' }, body));
}

export function prov(src) {
  return el('span', { class: `prov prov--${src}`, text: src, title: PROV_HELP[src] || '' });
}

const PROV_HELP = {
  measured: 'Read off the footage, or its ground truth, directly.',
  derived: 'Computed from measured quantities by the stated formula.',
  modelled: 'An assumption. Editable in Capital.',
};

/**
 * A row of stat tiles. One item per tile:
 *   {k, v, u, sub, cls, src, title}
 * `src` puts a provenance chip in the key line — Intake, Leaderboard and
 * Capital all need one, and three private copies of this markup is how the
 * same figure ends up looking like three different objects. `v` and `sub` take
 * a Node as readily as a string.
 */
export function tiles(items, cols) {
  const n = cols || Math.min(items.length, 4);
  return el('div', {
    class: 'tiles',
    style: { gridTemplateColumns: `repeat(${n}, minmax(0,1fr))` },
  }, items.map((it) => el('div', { class: 'tile', title: it.title || null },
    el('div', { class: 'k' }, it.k, it.src ? ' ' : null, it.src ? prov(it.src) : null),
    el('div', { class: `v ${it.cls || ''}` },
      it.v,
      it.u ? el('span', { class: 'u', text: it.u }) : null),
    it.sub ? el('div', { class: 'sub' }, it.sub) : null)));
}

// A sortable table. cols: [{key, label, get(row), fmt(v,row), align, width, sort}]
export function table(cols, rows, opts = {}) {
  const state = { key: opts.sortKey || cols[0].key, dir: opts.sortDir ?? -1 };
  const t = el('table', { class: 'tbl' });
  const thead = el('thead');
  const tbody = el('tbody');
  t.append(thead, tbody);

  const head = el('tr');
  for (const c of cols) {
    const th = el('th', {
      text: c.label,
      title: c.help || '',
      onclick: () => {
        if (state.key === c.key) state.dir *= -1;
        else { state.key = c.key; state.dir = -1; }
        render();
      },
    });
    th.dataset.key = c.key;
    head.append(th);
  }
  thead.append(head);

  function render() {
    const col = cols.find((c) => c.key === state.key) || cols[0];
    const sorted = [...rows].sort((a, b) => {
      const va = col.sort ? col.sort(a) : col.get(a);
      const vb = col.sort ? col.sort(b) : col.get(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;         // nulls always last, both directions
      if (vb == null) return -1;
      if (typeof va === 'string' || typeof vb === 'string')
        return String(va).localeCompare(String(vb)) * -state.dir;
      return (va - vb) * state.dir;
    });
    for (const th of thead.querySelectorAll('th'))
      th.classList.toggle('sorted', th.dataset.key === state.key);
    clear(tbody);
    for (const r of sorted) {
      const tr = el('tr', { data: { id: opts.rowId ? opts.rowId(r) : '' } });
      if (opts.onRow) tr.addEventListener('click', () => opts.onRow(r, tr));
      for (const c of cols) {
        const v = c.get(r);
        const cell = c.fmt ? c.fmt(v, r) : (v ?? '—');
        tr.append(el('td', { class: c.cls ? c.cls(v, r) : '' },
          cell instanceof Node ? cell : String(cell)));
      }
      tbody.append(tr);
    }
    if (opts.onRender) opts.onRender(tbody);
  }
  render();
  t.rerender = render;
  t.select = (id) => {
    for (const tr of tbody.querySelectorAll('tr'))
      tr.classList.toggle('sel', tr.dataset.id === id);
  };
  return t;
}

// Inline SVG sparkline. Values may contain nulls (gaps are not drawn).
export function sparkline(values, opts = {}) {
  const w = opts.width || 160, h = opts.height || 34;
  const pad = 1.5;
  const nums = values.filter((v) => v != null && !Number.isNaN(v));
  // ns(), not el(): document.createElement('svg') puts the root in the HTML
  // namespace, where it has no box and paints nothing however correct its
  // children are.
  const svg = ns('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}`,
                          preserveAspectRatio: 'none', class: 'spark' });
  if (nums.length < 2) return svg;
  const lo = opts.min ?? Math.min(...nums), hi = opts.max ?? Math.max(...nums);
  const span = hi - lo || 1;
  const x = (i) => pad + (i / (values.length - 1)) * (w - pad * 2);
  const y = (v) => h - pad - ((v - lo) / span) * (h - pad * 2);

  let dPath = '', pen = false;
  values.forEach((v, i) => {
    if (v == null || Number.isNaN(v)) { pen = false; return; }
    dPath += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  if (opts.fill) {
    const first = values.findIndex((v) => v != null);
    const last = values.length - 1 - [...values].reverse().findIndex((v) => v != null);
    svg.append(ns('path', {
      d: `${dPath}L${x(last).toFixed(1)},${h - pad}L${x(first).toFixed(1)},${h - pad}Z`,
      fill: opts.fill, stroke: 'none', opacity: opts.fillOpacity ?? 0.18,
    }));
  }
  svg.append(ns('path', {
    d: dPath, fill: 'none', stroke: opts.stroke || 'currentColor',
    'stroke-width': opts.strokeWidth || 1.25,
    'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    'vector-effect': 'non-scaling-stroke',
  }));
  if (opts.baseline != null) {
    svg.append(ns('line', {
      x1: pad, x2: w - pad, y1: y(opts.baseline), y2: y(opts.baseline),
      stroke: opts.baselineStroke || 'currentColor', 'stroke-width': 0.6,
      'stroke-dasharray': '2 2', opacity: 0.5,
    }));
  }
  return svg;
}

export function ns(tag, attrs = {}) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  return n;
}

// A metric row with label, provenance, value and a percentile bar.
export function metricRow(m, value, pct, fmtValue) {
  const row = el('div', { class: 'mrow' },
    el('span', { class: 'lbl' }, m.label, ' ', prov(m.src)),
    el('span', { class: 'val', text: fmtValue }),
    el('span', { class: 'mono', style: { fontSize: '10px', opacity: 0.6 },
                 text: m.unit }));
  const bar = el('div', { class: 'bar' },
    el('i', { style: { width: `${Math.round((pct ?? 0) * 100)}%` } }));
  bar.title = pct == null ? 'no cohort percentile' : `${Math.round(pct * 100)}th percentile`;
  row.append(bar);
  // A metric with no definition is a catalogue gap, not a row that should read
  // "undefined" to a reader.
  row.title = (m.definition || '') + (m.cite ? `  (${m.cite})` : '');
  return row;
}

// A labelled slider bound to an object property.
export function slider(label, obj, key, { min, max, step, fmt, onInput }) {
  const out = el('b', { text: fmt ? fmt(obj[key]) : String(obj[key]) });
  const input = el('input', {
    type: 'range', min, max, step, value: obj[key],
    oninput: (e) => {
      obj[key] = Number(e.target.value);
      out.textContent = fmt ? fmt(obj[key]) : String(obj[key]);
      if (onInput) onInput(obj[key]);
    },
  });
  return el('div', { class: 'field' },
    el('label', {}, el('span', { text: label }), out), input);
}

export function chipRow(items, { active, onPick, multi = false } = {}) {
  const wrap = el('div', { class: 'chips' });
  const sel = new Set(multi ? (active || []) : (active != null ? [active] : []));
  for (const it of items) {
    const c = el('button', {
      class: `chip${sel.has(it.value) ? ' on' : ''}`, text: it.label,
      title: it.title || '',
      onclick: () => {
        if (multi) {
          sel.has(it.value) ? sel.delete(it.value) : sel.add(it.value);
        } else {
          sel.clear(); sel.add(it.value);
        }
        for (const b of wrap.children)
          b.classList.toggle('on', sel.has(b.dataset.value));
        onPick(multi ? [...sel] : it.value);
      },
    });
    c.dataset.value = it.value;
    wrap.append(c);
  }
  return wrap;
}
