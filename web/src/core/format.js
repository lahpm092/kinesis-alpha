// Formatting is a house style, not a per-scene decision. Money in particular:
// a finance reader wants magnitude at a glance and the exact figure on demand.

export const fmt = {
  n(v, d = 1) { return v == null || Number.isNaN(v) ? '—' : v.toFixed(d); },

  int(v) { return v == null ? '—' : Math.round(v).toLocaleString('en-GB'); },

  pct(v, d = 0) { return v == null ? '—' : `${(v * 100).toFixed(d)}%`; },

  // 0..100 index values
  idx(v) { return v == null ? '—' : v.toFixed(1); },

  eur(v, d = 1) {
    if (v == null || Number.isNaN(v)) return '—';
    const a = Math.abs(v);
    const sign = v < 0 ? '−' : '';
    if (a >= 1e9) return `${sign}€${(a / 1e9).toFixed(d)}bn`;
    if (a >= 1e6) return `${sign}€${(a / 1e6).toFixed(d)}m`;
    if (a >= 1e3) return `${sign}€${(a / 1e3).toFixed(0)}k`;
    return `${sign}€${a.toFixed(0)}`;
  },

  eurExact(v) {
    if (v == null) return '—';
    return `€${Math.round(v).toLocaleString('en-GB')}`;
  },

  signed(v, d = 1) {
    if (v == null) return '—';
    return `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(d)}`;
  },

  t(t) {
    const m = Math.floor(t / 60), s = t - m * 60;
    return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
  },

  clock(t) {  // match clock, mm:ss
    const m = Math.floor(t / 60), s = Math.floor(t - m * 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  },

  dur(sec) {
    if (sec == null) return '—';
    if (sec < 90) return `${sec.toFixed(0)}s`;
    const m = sec / 60;
    return m < 90 ? `${m.toFixed(1)} min` : `${(m / 60).toFixed(1)} h`;
  },

  // format a metric value using its catalogue entry
  metric(value, m) {
    if (value == null || Number.isNaN(value)) return '—';
    const d = m && m.fmt ? Number(m.fmt.replace(/[^0-9]/g, '')) : 2;
    return value.toFixed(Number.isFinite(d) ? d : 2);
  },
};
