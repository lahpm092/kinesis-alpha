// Design tokens mirrored for canvas / three.js, which cannot read CSS vars.
export const T = {
  paper: '#F2EAD9', paper2: '#EAE0CA', paper3: '#E2D6BB',
  ink: '#29231A', ink2: '#5C523F', ink3: '#8A7D63',
  hair: '#D5C8AC', hair2: '#C4B492',
  sienna: '#A34A24', sienna2: '#C25E32', gold: '#8C6D2F',

  coal: '#14100A', coal2: '#1D1710', coal3: '#2A2117', coalHair: '#3A2F1F',
  bone: '#EFE4CB', bone2: '#B3A382', amber: '#FFB454', amber2: '#E89B3E',

  ledger: '#17161A', ledger2: '#201E24', ledger3: '#2A272F',
  ledgerHair: '#3A3542', ledgerInk: '#E8E2D6', ledgerInk2: '#9C9488',

  up: '#3F7D5B', up2: '#62A87E', down: '#A8422F', down2: '#C9634C', flat: '#8A7D63',

  measured: '#3F7D5B', derived: '#8C6D2F', modelled: '#7A6FA3',

  sideA: '#C9563A', sideB: '#4E6E8E',

  serif: '"Iowan Old Style", "Palatino", "Book Antiqua", Georgia, serif',
  mono: 'ui-monospace, "SF Mono", Menlo, monospace',
};

export const sideColor = (side) => (side === 'a' ? T.sideA : T.sideB);

export const provColor = (src) =>
  src === 'measured' ? T.measured : src === 'derived' ? T.derived : T.modelled;

// A sequential ramp in the sepia family, for heat/percentile fills.
export function ramp(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [
    [0.00, [213, 200, 172]],
    [0.45, [196, 148, 96]],
    [0.75, [194, 94, 50]],
    [1.00, [163, 74, 36]],
  ];
  let i = 0;
  while (i < stops.length - 2 && t > stops[i + 1][0]) i++;
  const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
  const a = (t - t0) / (t1 - t0 || 1);
  const c = c0.map((v, k) => Math.round(v + (c1[k] - v) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
