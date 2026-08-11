// sim/net.js — the goal nets, as actual soft bodies.
//
// A net is a lattice of small dynamic spheres held together by Rapier spring
// joints and pinned to the frame. Nothing here is animated: a shot deforms the
// net because momentum arrives at the nodes, and the net recovers because the
// springs pull it back. No three.js, no Rapier import — `world` and `RAPIER`
// are handed in, which is what keeps this module testable headless.
//
// ---------------------------------------------------------------------------
// TOPOLOGY
//
// Two surfaces per net, sharing their seam so there is no visible split:
//
//   shell  the roof + back panel as one swept surface. For every column across
//          the mouth the profile runs from the crossbar (depth 0, y = H) back
//          along the roof to `topDepth`, then down the sloping back to the
//          ground at `baseDepth`. This is the surface a shot hits.
//   sides  the two triangular panels between a post, the ground and the shell's
//          edge column. Coarser, because they rarely take a direct hit — and
//          that is a stated limitation, not an oversight: their rows are
//          fractions of a height that falls away toward the back, so the weave
//          near the post is the loosest in the net and a ball already inside the
//          goal, travelling sideways at more than ~10 m/s, can pass through it.
//          `sideProbeRadius` reports how far off closing that gap the lattice
//          is, and `sideRows` is the dial. It is left open on purpose: closing
//          it means either many more nodes or a ball-probe near 0.4 m that would
//          leave the ball visibly floating clear of the mesh on every shot, and
//          the ball is only ever there after a goal the match engine is about to
//          restart from the centre spot.
//
// The shell's boundary is pinned all the way round, which is exactly how a real
// goal is rigged — crossbar on top, side stanchions down the two edges, ground
// bar along the back. Only the interior moves, so the net is a membrane with
// fixed edges rather than a curtain that can swing away from its frame.
//
// ---------------------------------------------------------------------------
// WHY THESE NUMBERS
//
// Every default below was swept and measured, not guessed. What the numbers buy
// (22 x 8 lattice, 386 nodes of which 269 are dynamic, 1470 joints per net):
//
//   hangs 0.054 m below its built shape under gravity
//   bulges 0.28 m on a 27 m/s shot, and stops shots from 12 to 36 m/s
//   is back within 3 cm and all 269 nodes asleep 0.92 s later
//   costs, in a world with 22 players and both nets: 0.04 ms/step with the nets
//   asleep, 0.43 ms/step average and 0.8 ms worst-case through an impact —
//   under 5% of a 60 Hz frame at its worst
//
// nodeMass 0.035 kg   × 269 dynamic nodes ≈ 9 kg of moving net. A full-size goal
//                     net is 5–9 kg, so a 0.43 kg ball at 25 m/s carries enough
//                     momentum to visibly throw the mesh — which is the point.
//
// stiffness 300 N/m   Two requirements pull opposite ways. Taut under gravity:
//                     a hanging chain of 7 nodes carries ~2.4 N, which at
//                     300 N/m stretches a 0.33 m edge by 8 mm. Soft under a
//                     shot: measured peak bulge 0.28 m. At 700 N/m the bulge
//                     drops to 0.25 m and the recovery takes three times as
//                     long — stiffer looks worse in both directions.
//
// damping 2.3 N·s/m   Critical damping for one node is 2·√(k·m) = 6.5, so this
//                     is ζ ≈ 0.35. Sweeping ζ from 0.35 to 0.7 barely moves the
//                     bulge or the settle time; below ~0.2 the mesh rings.
//
// linearDamping 6.0   Air drag on the mesh itself, and the parameter that
//                     actually governs how long the net keeps moving: at 1.5 it
//                     takes ~4.9 s to go quiet, at 4.0 ~2.2 s, at 8.0 ~1.0 s.
//                     6.0 lands at ~0.9 s, which reads as one billow, one small
//                     rebound, then still.
//
// diagonals ×0.30     One diagonal per cell, alternating direction. Not
//                     optional: a square lattice of distance springs has no
//                     shear stiffness at all, and with the diagonals removed
//                     the panel does not sag — it inverts and diverges.
//
// preTension 0.95     Rest lengths 5% under the built lengths, because real nets
//                     are hung taut. At 2% the net hangs 0.11 m low, at 5% it is
//                     0.054 m, and going further starts to fight the ropes.
//
// ropeSlack 1.12      See `link` — the constraint that stops a hard shot passing
//                     straight through the mesh.
//
// The nets sleep. Rapier puts a joint-connected island to sleep once it stops
// moving, so an untouched net costs essentially nothing per step and only the
// net that was actually hit is in the solver. Two things had to be true for that
// to happen: eight solver iterations (four leaves enough residual noise that the
// island never falls under the sleep threshold — physics.js sets this), and no
// collision between the nodes and the turf (a half-buried node sphere grinds
// against the contact solver forever).

const DEFAULTS = {
  // --- lattice resolution -------------------------------------------------
  // Resolution is a visual-fidelity decision, not a physics one: see
  // `minProbeRadius`. Finer cells let the ball sit closer to the drawn mesh,
  // and cost nodes. 22 x 8 is where the curve flattens.
  cols: 22,        // cells across the 7.44 m mouth  → 0.34 m
  roofSegs: 3,     // cells from the crossbar back along the roof
  backSegs: 8,     // cells down the sloping back panel
  sideRows: 5,     // cells up each side panel — see `sideProbeRadius`

  // --- goal box shape -----------------------------------------------------
  topDepth: 0.90,  // how far the roof runs back before the panel starts
  baseDepth: 1.90, // where the back panel meets the ground

  // --- material -----------------------------------------------------------
  nodeMass: 0.035,
  nodeRadius: 0.15,
  stiffness: 300,
  damping: 2.3,
  diagonalScale: 0.30,
  linearDamping: 6.0,
  preTension: 0.95,
  ropeSlack: 1.12,

  groups: null,    // packed Rapier interaction groups for the node colliders
};

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const n = norm(a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

/**
 * @param {object}  world     Rapier World
 * @param {object}  RAPIER    the initialised Rapier module
 * @param {object}  opts
 * @param {object}  opts.anchorPoints  where the net hangs, in world space:
 *   { postA:[x,y,z], postB:[x,y,z], height:number, out:[x,y,z] }
 *   postA/postB are the two post bases, `height` the crossbar, `out` a unit
 *   vector pointing away from the pitch (the direction the net runs).
 * @returns {{handles:Array, positions:Float32Array, lineIndices:Uint16Array,
 *            step:(dt?:number)=>void, dispose:()=>void, ...}}
 */
export function createNet(world, RAPIER, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const ap = o.anchorPoints;
  if (!ap) throw new Error('createNet: anchorPoints required');

  const A = ap.postA, B = ap.postB;
  const H = ap.height;
  const w = unit(ap.out);                 // back, away from the pitch
  const span = norm(sub(B, A));           // post centre to post centre
  const u = unit(sub(B, A));              // across the mouth
  const cols = o.cols;
  const P = o.roofSegs + o.backSegs;      // profile cells, crossbar → ground
  const S = o.sideRows;

  // ---- the profile: (depth, height) at every step from crossbar to ground --
  const prof = new Array(P + 1);
  for (let j = 0; j <= o.roofSegs; j++) {
    prof[j] = [o.topDepth * (j / o.roofSegs), H];
  }
  for (let j = o.roofSegs + 1; j <= P; j++) {
    const t = (j - o.roofSegs) / o.backSegs;
    prof[j] = [o.topDepth + (o.baseDepth - o.topDepth) * t, H * (1 - t)];
  }

  // ---- node table ---------------------------------------------------------
  // Shell first (row-major by profile step), then the two side panels. Fixed
  // and dynamic nodes share one index space so `positions` and `lineIndices`
  // stay simple and the renderer never has to remap anything.
  const shellCount = (P + 1) * (cols + 1);
  const shellIdx = (i, j) => j * (cols + 1) + i;

  // A side panel column collapses to a point once the profile reaches the
  // ground, so the last column is skipped and its nodes alias the shell.
  const sideCols = P;                       // j = 0 .. P-1
  const sideBase = [shellCount, shellCount + sideCols * S];
  const edgeI = [0, cols];
  const sideIdx = (s, j, k) => {
    if (k >= S) return shellIdx(edgeI[s], j);          // seam = shell edge
    if (j >= sideCols) return shellIdx(edgeI[s], j);   // degenerate last column
    return sideBase[s] + j * S + k;
  };

  const nodeCount = shellCount + 2 * sideCols * S;
  if (nodeCount > 65535) throw new Error('createNet: lattice exceeds Uint16 indices');

  const positions = new Float32Array(nodeCount * 3);
  const rest = new Float32Array(nodeCount * 3);
  const fixed = new Uint8Array(nodeCount);
  const bare = new Uint8Array(nodeCount);   // no collider, see below
  const handles = new Array(nodeCount);

  const place = (idx, across, depth, height) => {
    positions[idx * 3 + 0] = A[0] + u[0] * across + w[0] * depth;
    positions[idx * 3 + 1] = A[1] + u[1] * across + w[1] * depth + height;
    positions[idx * 3 + 2] = A[2] + u[2] * across + w[2] * depth;
  };

  for (let j = 0; j <= P; j++) {
    const [d, y] = prof[j];
    for (let i = 0; i <= cols; i++) {
      const idx = shellIdx(i, j);
      place(idx, (span * i) / cols, d, y);
      // Pinned all the way round: crossbar (j=0), top back rail (j=roofSegs),
      // ground bar (j=P) and the two side stanchions (i=0, i=cols). That is the
      // rigging of a real box goal, and it is structural, not cosmetic — a roof
      // hung only from the crossbar has a 7.44 m unsupported span with gravity
      // fully normal to it, and droops half a metre before the springs catch it.
      fixed[idx] =
        (j === 0 || j === o.roofSegs || j === P || i === 0 || i === cols) ? 1 : 0;
      // The crossbar row is the one place a collider would lie about the goal:
      // it sits on the bar's underside, so a ball squeezing under the bar would
      // be turned away by netting that is not really in its path. The bar's own
      // collider is already there. Everything else gets one — including the
      // ground row, without which a rolling ball leaves the goal underneath the
      // net, and the stanchions, without which it leaves out of the side.
      bare[idx] = j === 0 ? 1 : 0;
    }
  }
  for (let s = 0; s < 2; s++) {
    for (let j = 0; j < sideCols; j++) {
      const [d, y] = prof[j];
      for (let k = 0; k < S; k++) {
        const idx = sideIdx(s, j, k);
        place(idx, (span * edgeI[s]) / cols, d, (y * k) / S);
        // Pinned to the ground (k=0) and up the post (j=0).
        fixed[idx] = (k === 0 || j === 0) ? 1 : 0;
      }
    }
  }
  rest.set(positions);

  // ---- bodies -------------------------------------------------------------
  const dynIndex = [];
  const dynBodies = [];
  const nodeShape = RAPIER.ColliderDesc.ball(o.nodeRadius)
    .setMass(o.nodeMass)
    .setRestitution(0.0)
    .setFriction(0.6);
  if (o.groups != null) nodeShape.setCollisionGroups(o.groups);

  for (let n = 0; n < nodeCount; n++) {
    const x = positions[n * 3], y = positions[n * 3 + 1], z = positions[n * 3 + 2];
    if (fixed[n]) {
      handles[n] = world.createRigidBody(
        RAPIER.RigidBodyDesc.fixed().setTranslation(x, y, z));
    } else {
      const body = world.createRigidBody(
        RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(x, y, z)
          .setLinearDamping(o.linearDamping)
          .lockRotations());          // point masses: rotation is wasted solver work
      handles[n] = body;
      dynIndex.push(n);
      dynBodies.push(body);
    }
    if (!bare[n]) world.createCollider(nodeShape, handles[n]);
  }

  // ---- joints -------------------------------------------------------------
  const joints = [];
  const lines = [];
  let maxCell = 0;

  const ZERO = { x: 0, y: 0, z: 0 };
  const link = (a, b, scale, draw) => {
    if (a === b) return;
    if (fixed[a] && fixed[b]) {                  // two anchors: nothing to solve
      if (draw) lines.push(a, b);
      return;
    }
    const dx = positions[b * 3] - positions[a * 3];
    const dy = positions[b * 3 + 1] - positions[a * 3 + 1];
    const dz = positions[b * 3 + 2] - positions[a * 3 + 2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-4) return;
    joints.push(world.createImpulseJoint(
      RAPIER.JointData.spring(
        len * o.preTension, o.stiffness * scale, o.damping * scale,
        ZERO, ZERO),
      handles[a], handles[b], true));
    // A spring alone lets the mesh stretch without limit under a hard shot, and
    // the cells then open wide enough for the ball to worm straight through —
    // which is exactly what a 0.4 kg ball does *not* do to a real net. Cord is
    // very nearly inextensible, so every structural edge also carries a rope
    // joint: a hard cap at `ropeSlack` of the built length. The spring gives the
    // soft, damped feel; the rope makes the bulge come from the panel deflecting
    // rather than from the strands growing.
    if (draw) {
      joints.push(world.createImpulseJoint(
        RAPIER.JointData.rope(len * o.ropeSlack, ZERO, ZERO),
        handles[a], handles[b], true));
      lines.push(a, b);
    }
  };

  // shell: across, down the profile, and one alternating diagonal per cell
  for (let j = 0; j <= P; j++) {
    for (let i = 0; i < cols; i++) link(shellIdx(i, j), shellIdx(i + 1, j), 1, true);
  }
  for (let i = 0; i <= cols; i++) {
    for (let j = 0; j < P; j++) link(shellIdx(i, j), shellIdx(i, j + 1), 1, true);
  }
  for (let j = 0; j < P; j++) {
    for (let i = 0; i < cols; i++) {
      const flip = (i + j) & 1;
      const a = flip ? shellIdx(i + 1, j) : shellIdx(i, j);
      const b = flip ? shellIdx(i, j + 1) : shellIdx(i + 1, j + 1);
      link(a, b, o.diagonalScale, false);        // load-bearing, not drawn
      // widest gap a ball could slip through is the cell's half-diagonal
      const dx = positions[b * 3] - positions[a * 3];
      const dy = positions[b * 3 + 1] - positions[a * 3 + 1];
      const dz = positions[b * 3 + 2] - positions[a * 3 + 2];
      maxCell = Math.max(maxCell, Math.hypot(dx, dy, dz) * 0.5);
    }
  }

  // sides
  let maxSideCell = 0;
  for (let s = 0; s < 2; s++) {
    for (let k = 0; k < S; k++) {                // k = S is the seam, already linked
      for (let j = 0; j < P; j++) link(sideIdx(s, j, k), sideIdx(s, j + 1, k), 1, true);
    }
    for (let j = 0; j <= P; j++) {
      for (let k = 0; k < S; k++) link(sideIdx(s, j, k), sideIdx(s, j, k + 1), 1, true);
    }
    // The side panels are graded — their rows are fractions of a profile height
    // that falls to zero at the back — so their cells are widest at the post and
    // are the loosest weave in the net. Measured separately from the shell
    // because sizing the ball's probe off *these* would push it to nearly 0.4 m
    // and leave the ball floating well clear of the mesh on every shot.
    for (let j = 0; j < P - 1; j++) {
      for (let k = 0; k < S; k++) {
        const a = sideIdx(s, j, k), b = sideIdx(s, j + 1, k + 1);
        if (a === b) continue;
        const dx = positions[b * 3] - positions[a * 3];
        const dy = positions[b * 3 + 1] - positions[a * 3 + 1];
        const dz = positions[b * 3 + 2] - positions[a * 3 + 2];
        maxSideCell = Math.max(maxSideCell, Math.hypot(dx, dy, dz) * 0.5);
      }
    }
  }

  const lineIndices = new Uint16Array(lines);

  // ---- read-back ----------------------------------------------------------
  // Called once per rendered frame, after world.step(). `translation(target)`
  // writes into the scratch vector, so this loop allocates nothing.
  const scratch = { x: 0, y: 0, z: 0 };
  const api = {
    handles,
    positions,
    lineIndices,
    nodeCount,
    dynamicCount: dynBodies.length,
    jointCount: joints.length,
    // The smallest ball radius that cannot pass between four nodes — the cell's
    // half-diagonal, less what the node spheres already fill. physics.js sizes
    // the ball's net-probe collider from this (with margin for the cells
    // stretching under load), so changing `cols` here can never silently open a
    // hole in the net.
    minProbeRadius: Math.max(0, maxCell - o.nodeRadius),
    // What the same figure would have to be to close the side panels too. When
    // this is much above `minProbeRadius`, a ball squirting sideways along the
    // goal line inside the front corner can slip out through a side panel;
    // `sideRows` is the dial.
    sideProbeRadius: Math.max(0, maxSideCell - o.nodeRadius),
    tuning: {
      cols, roofSegs: o.roofSegs, backSegs: o.backSegs, sideRows: S,
      nodeMass: o.nodeMass, nodeRadius: o.nodeRadius,
      stiffness: o.stiffness, damping: o.damping,
      diagonalScale: o.diagonalScale, linearDamping: o.linearDamping,
      preTension: o.preTension, ropeSlack: o.ropeSlack, cellHalfDiagonal: maxCell,
    },
    bulge: 0,    // m,   furthest any node currently is from where it hangs
    motion: 0,   // m/s, fastest node, from the position delta — no extra reads

    step(dt = 1 / 60) {
      let bulge = 0, moved = 0;
      for (let n = 0; n < dynBodies.length; n++) {
        const i = dynIndex[n] * 3;
        dynBodies[n].translation(scratch);
        const dx = scratch.x - positions[i];
        const dy = scratch.y - positions[i + 1];
        const dz = scratch.z - positions[i + 2];
        const step2 = dx * dx + dy * dy + dz * dz;
        if (step2 > moved) moved = step2;
        positions[i] = scratch.x;
        positions[i + 1] = scratch.y;
        positions[i + 2] = scratch.z;
        const ex = scratch.x - rest[i];
        const ey = scratch.y - rest[i + 1];
        const ez = scratch.z - rest[i + 2];
        const off2 = ex * ex + ey * ey + ez * ez;
        if (off2 > bulge) bulge = off2;
      }
      api.bulge = Math.sqrt(bulge);
      api.motion = Math.sqrt(moved) / Math.max(dt, 1e-6);
    },

    /**
     * Take the current shape as the shape the net hangs in. Called once after
     * the world has been settled under gravity, so `bulge` afterwards means
     * "deformed by something that hit it" rather than "has weight".
     */
    rebase() {
      rest.set(positions);
      api.bulge = 0;
    },

    dispose() {
      // Removing a body removes the joints attached to it, so the bodies are
      // enough — and the fixed anchors have to go too or they leak.
      for (const b of handles) if (b) world.removeRigidBody(b);
      handles.length = 0;
      dynBodies.length = 0;
      joints.length = 0;
    },
  };
  return api;
}

export { DEFAULTS as NET_DEFAULTS };
