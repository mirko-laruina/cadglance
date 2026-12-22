//! Picking on a built `Scene`: nearest visible segment, or nearest snap point (see `SnapKind`),
//! scanned in parallel. Coordinates are world, relative to `Scene::origin`.

use crate::entities::P2;
use crate::geom::{NO_LAYER, Scene};

#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub batch: usize,
    pub inst: usize,
    /// First vertex of the segment.
    pub vertex: usize,
    /// Entity handle (0 = unknown).
    pub id: u32,
    pub dist: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)] // web/index.html uses these numbers
pub enum SnapKind {
    End = 0,
    Mid = 1,
    Center = 2,
    Quadrant = 3,
    /// Intersection of two segments, computed near the cursor.
    Cross = 4,
}

impl SnapKind {
    /// Distance factor: where two kinds meet, the more exact one wins.
    fn weight(self) -> f64 {
        match self {
            SnapKind::Mid => 1.15,
            SnapKind::Cross => 1.05,
            _ => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Snap {
    pub p: P2,
    pub kind: SnapKind,
    pub dist: f64,
}

/// A segment near the cursor, in world coordinates.
struct Near {
    d: f64,
    a: P2,
    b: P2,
}

/// Segments checked for intersections: the closest ones, so a dense area does not slow the cursor.
const MAX_NEAR: usize = 64;

fn keep_closest(v: &mut Vec<Near>) {
    if v.len() > MAX_NEAR {
        v.select_nth_unstable_by(MAX_NEAR - 1, |s, t| s.d.total_cmp(&t.d));
        v.truncate(MAX_NEAR);
    }
}

/// Intersection of two segments. None when both only touch with their ends: that point is an
/// endpoint already, or the joint between two pieces of a curve.
fn crossing(s: &Near, t: &Near) -> Option<P2> {
    let r = [s.b[0] - s.a[0], s.b[1] - s.a[1]];
    let q = [t.b[0] - t.a[0], t.b[1] - t.a[1]];
    let w = [t.a[0] - s.a[0], t.a[1] - s.a[1]];
    let det = r[0] * q[1] - r[1] * q[0];
    if det.abs() <= 1e-9 * r[0].hypot(r[1]) * q[0].hypot(q[1]) {
        return None; // parallel
    }
    let u = (w[0] * q[1] - w[1] * q[0]) / det;
    let v = (w[0] * r[1] - w[1] * r[0]) / det;
    let at_end = |x: f64| !(1e-3..=1.0 - 1e-3).contains(&x);
    let inside = (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v);
    (inside && !(at_end(u) && at_end(v))).then(|| [s.a[0] + u * r[0], s.a[1] + u * r[1]])
}

/// Instance transform (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f.
pub fn inst_xf(scene: &Scene, i: usize) -> [f64; 6] {
    let a = &scene.instances[i * 6..i * 6 + 6];
    [a[0] as f64, a[1] as f64, a[2] as f64, a[3] as f64, a[4] as f64, a[5] as f64]
}

pub fn apply(m: &[f64; 6], x: f64, y: f64) -> P2 {
    [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}

/// Effective layer of a vertex layer inside instance `i` (layer-0 entities take the INSERT layer).
pub fn eff_layer(scene: &Scene, lay: u16, i: usize) -> u16 {
    let inherit = scene.inst_layers[i * 2];
    if lay == scene.layer0 && inherit != NO_LAYER { inherit } else { lay }
}

pub struct Picker {
    /// Local bounding box of each batch (relative to its center).
    boxes: Vec<[f32; 4]>,
}

impl Picker {
    pub fn new(scene: &Scene) -> Picker {
        let boxes = scene
            .blocks
            .iter()
            .map(|b| {
                let mut bb = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for k in b.vertex_start..b.vertex_start + b.vertex_count {
                    let (x, y) = (scene.positions[k * 2], scene.positions[k * 2 + 1]);
                    bb = [bb[0].min(x), bb[1].min(y), bb[2].max(x), bb[3].max(y)];
                }
                // a center can be outside its arc
                for p in scene.snap_positions[b.snap_start * 2..(b.snap_start + b.snap_count) * 2].chunks_exact(2) {
                    bb = [bb[0].min(p[0]), bb[1].min(p[1]), bb[2].max(p[0]), bb[3].max(p[1])];
                }
                bb
            })
            .collect();
        Picker { boxes }
    }

    /// Nearest segment with `want_seg`, nearest snap point without.
    /// `visible(layer)` tells whether a layer is shown (NO_LAYER is always shown), `frozen(layer)`
    /// whether it also hides the content of the INSERTs on it.
    pub fn pick(
        &self,
        scene: &Scene,
        w: P2,
        tol: f64,
        visible: &(dyn Fn(u16) -> bool + Sync),
        frozen: &dyn Fn(u16) -> bool,
        want_seg: bool,
    ) -> (Option<Hit>, Option<Snap>) {
        // Jobs: (batch, instance, range, is it a range of snap points or of vertices) for instances whose box is near the point.
        const SPAN: usize = 1 << 16;
        let mut jobs = Vec::new();
        for (bi, b) in scene.blocks.iter().enumerate() {
            if b.vertex_count == 0 {
                continue;
            }
            let bb = self.boxes[bi];
            for i in b.inst_start..b.inst_start + b.inst_count {
                if !scene.inst_shown(i, frozen) {
                    continue;
                }
                let m = inst_xf(scene, i);
                let det = m[0] * m[3] - m[1] * m[2];
                if det.abs() < 1e-30 {
                    continue;
                }
                let s = det.abs().sqrt();
                let (px, py) = (w[0] - m[4], w[1] - m[5]);
                let (lx, ly) = ((m[3] * px - m[2] * py) / det, (-m[1] * px + m[0] * py) / det);
                let tl = tol / s;
                if lx < bb[0] as f64 - tl || lx > bb[2] as f64 + tl || ly < bb[1] as f64 - tl || ly > bb[3] as f64 + tl {
                    continue;
                }
                let snaps = if want_seg { 0 } else { b.snap_count };
                for (start, count, points) in [(b.vertex_start, b.vertex_count, false), (b.snap_start, snaps, true)] {
                    for k in (start..start + count).step_by(SPAN) {
                        jobs.push((bi, i, k, (k + SPAN).min(start + count), points, lx, ly, s));
                    }
                }
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len().max(1));
        let results: Vec<(Option<Hit>, Option<Snap>, Vec<Near>)> = std::thread::scope(|sc| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    sc.spawn(|| {
                        let (mut seg, mut snap): (Option<Hit>, Option<Snap>) = (None, None);
                        let mut near = Vec::new();
                        loop {
                            let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&(bi, i, k0, k1, points, lx, ly, s)) = jobs.get(j) else { break };
                            let p = &scene.positions;
                            let m = inst_xf(scene, i);
                            let mut try_snap = |x: f64, y: f64, kind: SnapKind| {
                                let d = (x - lx).hypot(y - ly) * s * kind.weight();
                                if d < snap.map_or(tol, |h| h.dist) {
                                    snap = Some(Snap { p: apply(&m, x, y), kind, dist: d });
                                }
                            };
                            if points {
                                for j in k0..k1 {
                                    let (x, y) = (scene.snap_positions[j * 2] as f64, scene.snap_positions[j * 2 + 1] as f64);
                                    if (x - lx).abs() * s < tol && visible(eff_layer(scene, scene.snap_layers[j], i)) {
                                        try_snap(x, y, scene.snap_kinds[j]);
                                    }
                                }
                                continue;
                            }
                            let mut k = k0;
                            while k + 1 < k1 {
                                let r = seg.map_or(tol, |h| h.dist) / s;
                                let (x0, y0, x1, y1) =
                                    (p[k * 2] as f64, p[k * 2 + 1] as f64, p[k * 2 + 2] as f64, p[k * 2 + 3] as f64);
                                let far = (x0 < lx - r && x1 < lx - r)
                                    || (x0 > lx + r && x1 > lx + r)
                                    || (y0 < ly - r && y1 < ly - r)
                                    || (y0 > ly + r && y1 > ly + r);
                                if !far && visible(eff_layer(scene, scene.layers[k], i)) {
                                    let (dx, dy) = (x1 - x0, y1 - y0);
                                    let l2 = dx * dx + dy * dy;
                                    let t = if l2 > 0.0 { (((lx - x0) * dx + (ly - y0) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                                    let d = (x0 + t * dx - lx).hypot(y0 + t * dy - ly) * s;
                                    if want_seg {
                                        if d < seg.map_or(tol, |h| h.dist) {
                                            seg = Some(Hit { batch: bi, inst: i, vertex: k, id: scene.ids[k / 2], dist: d });
                                        }
                                    } else if d < tol {
                                        near.push(Near { d, a: apply(&m, x0, y0), b: apply(&m, x1, y1) });
                                        if near.len() >= 4 * MAX_NEAR {
                                            keep_closest(&mut near);
                                        }
                                        if scene.curved[k / 2] == 0 {
                                            try_snap(x0, y0, SnapKind::End);
                                            try_snap(x1, y1, SnapKind::End);
                                            try_snap((x0 + x1) / 2.0, (y0 + y1) / 2.0, SnapKind::Mid);
                                        }
                                    }
                                }
                                k += 2;
                            }
                        }
                        (seg, snap, near)
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().expect("pick worker panicked")).collect()
        });
        let seg = results.iter().filter_map(|r| r.0).min_by(|a, b| a.dist.total_cmp(&b.dist));
        let mut snap = results.iter().filter_map(|r| r.1).min_by(|a, b| a.dist.total_cmp(&b.dist));
        let mut near: Vec<Near> = results.into_iter().flat_map(|r| r.2).collect();
        keep_closest(&mut near);
        for (i, s) in near.iter().enumerate() {
            for p in near[i + 1..].iter().filter_map(|t| crossing(s, t)) {
                let dist = (p[0] - w[0]).hypot(p[1] - w[1]) * SnapKind::Cross.weight();
                if dist < snap.map_or(tol, |h| h.dist) {
                    snap = Some(Snap { p, kind: SnapKind::Cross, dist });
                }
            }
        }
        (seg, snap)
    }
}

/// All segments of entity `id` in batch `bi`, instance `inst`, in world coordinates.
pub fn entity_segments(scene: &Scene, bi: usize, inst: usize, id: u32) -> Vec<[P2; 2]> {
    let b = &scene.blocks[bi];
    let m = inst_xf(scene, inst);
    let p = &scene.positions;
    (b.vertex_start..b.vertex_start + b.vertex_count)
        .step_by(2)
        .filter(|k| scene.ids[k / 2] == id)
        .map(|k| {
            [apply(&m, p[k * 2] as f64, p[k * 2 + 1] as f64), apply(&m, p[k * 2 + 2] as f64, p[k * 2 + 3] as f64)]
        })
        .collect()
}
