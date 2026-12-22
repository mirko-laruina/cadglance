//! Lines with a linetype or a width: dashes along a path, and wide paths as triangles.

use crate::entities::P2;
use crate::hatch::dash_spans;

/// Turns sharper than this (cosine of the angle between the directions) are beveled, not mitered.
const MITER_MIN_COS: f64 = -0.87;

/// Straight piece of a path, with its width at both ends.
#[derive(Debug, Clone, Copy)]
pub struct Seg {
    pub a: P2,
    pub b: P2,
    pub width: [f64; 2],
    /// Part of a curve: its ends are not points of the drawing.
    pub curved: bool,
}

impl Seg {
    fn len(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }

    fn part(&self, t0: f64, t1: f64) -> Seg {
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let at = |t: f64| [mix(self.a[0], self.b[0], t), mix(self.a[1], self.b[1], t)];
        let width = [t0, t1].map(|t| mix(self.width[0], self.width[1], t));
        Seg { a: at(t0), b: at(t1), width, curved: self.curved }
    }
}

/// Does `t` start where `s` ends? Not exact: the end of an arc is computed.
pub fn joined(s: &Seg, t: &Seg) -> bool {
    let size = s.b[0].abs().max(s.b[1].abs()).max(1.0);
    (s.b[0] - t.a[0]).hypot(s.b[1] - t.a[1]) <= size * 1e-9
}

/// The dashes of a path, each as the pieces it is made of: the pattern goes on across the vertices.
/// As in AutoCAD, the path starts and ends with a dash, longer or shorter to make the pattern fit.
/// None: draw the path continuous, as the pattern does not fit, is not valid or gives more than `budget` dashes.
pub fn dash(path: &[Seg], pattern: &[f64], scale: f64, budget: usize) -> Option<Vec<Vec<Seg>>> {
    let pattern: Vec<f64> = pattern.iter().map(|d| d * scale).collect();
    let period: f64 = pattern.iter().map(|d| d.abs()).sum();
    let length: f64 = path.iter().map(Seg::len).sum();
    let repeats = length / period;
    // also false for NaN
    let fits = repeats >= 1.0 && repeats * pattern.len() as f64 <= budget as f64;
    if !fits || pattern.iter().all(|&d| d >= 0.0) || pattern.iter().all(|&d| d < 0.0) {
        return None;
    }
    let first = pattern[0].max(0.0);
    let end = if first > 0.0 { (length - repeats.floor() * period + first) / 2.0 } else { 0.0 };
    let mut spans = vec![[0.0, end]];
    dash_spans(&pattern, end - first, end, length - end, budget, |a, b| {
        spans.push([a, b]);
        true
    });
    spans.push([length - end, length]);
    spans.retain(|s| s[1] - s[0] > period * 1e-6); // rounding

    let mut out = Vec::with_capacity(spans.len());
    let (mut i, mut start) = (0, 0.0);
    for [x0, x1] in spans {
        let mut pieces = Vec::new();
        while let Some(s) = path.get(i) {
            let len = s.len();
            let (t0, t1) = ((x0 - start).max(0.0) / len, ((x1 - start) / len).min(1.0));
            if t1 > t0 {
                pieces.push(s.part(t0, t1));
            }
            if x1 <= start + len {
                break;
            }
            start += len;
            i += 1;
        }
        out.push(pieces);
    }
    Some(out)
}

/// Area of a wide path as counterclockwise triangles. They overlap where the path turns or crosses
/// itself: to be filled one by one or with the nonzero rule, not with even-odd.
pub fn wide_triangles(path: &[Seg]) -> Vec<[P2; 3]> {
    let mut tris = Vec::new();
    add_wide(path, &mut tris);
    tris.retain(|t| t.iter().flatten().all(|v| v.is_finite()));
    for t in &mut tris {
        if cross(t[0], t[1], t[2]) < 0.0 {
            t.swap(1, 2);
        }
    }
    tris
}

/// One quad per piece, as two triangles; quads share their ends at a mitered joint, the others get a bevel.
fn add_wide(path: &[Seg], out: &mut Vec<[P2; 3]>) {
    let segs: Vec<&Seg> = path.iter().filter(|s| s.len() > 0.0).collect();
    let n = segs.len();
    let dirs: Vec<P2> = segs.iter().map(|s| [(s.b[0] - s.a[0]) / s.len(), (s.b[1] - s.a[1]) / s.len()]).collect();
    // point at `along` in the direction `d` and `left` to its left
    let at = |p: P2, d: P2, along: f64, left: f64| [p[0] + d[0] * along - d[1] * left, p[1] + d[1] * along + d[0] * left];
    // right and left corners at the start and at the end of each piece
    let mut ends: Vec<[[P2; 2]; 2]> = (0..n)
        .map(|i| {
            let (s, [h0, h1]) = (segs[i], segs[i].width.map(|w| w / 2.0));
            [[at(s.a, dirs[i], 0.0, -h0), at(s.a, dirs[i], 0.0, h0)], [at(s.b, dirs[i], 0.0, -h1), at(s.b, dirs[i], 0.0, h1)]]
        })
        .collect();
    for i in 0..n {
        let j = (i + 1) % n;
        if n < 2 || !joined(segs[i], segs[j]) {
            continue; // the end of an open path
        }
        let (p, d, e) = (segs[i].b, dirs[i], dirs[j]);
        let (h, next_h) = (segs[i].width[1] / 2.0, segs[j].width[0] / 2.0);
        let (sin, cos) = (d[0] * e[1] - d[1] * e[0], d[0] * e[0] + d[1] * e[1]);
        let back = h * sin / (1.0 + cos);
        let room = segs[i].len().min(segs[j].len()) * 0.500001;
        if (h - next_h).abs() <= h * 1e-9 && cos > MITER_MIN_COS && back.abs() <= room {
            let miter = [at(p, d, back, -h), at(p, d, -back, h)];
            ends[i][1] = miter;
            ends[j][0] = miter;
        } else {
            let outer = if sin > 0.0 { 0 } else { 1 };
            out.push([p, ends[i][1][outer], ends[j][0][outer]]);
        }
    }
    for [[r0, l0], [r1, l1]] in ends {
        // the diagonal that is inside, when the quad is not convex
        if (cross(r0, l1, r1) > 0.0) != (cross(r0, l1, l0) > 0.0) {
            out.extend([[r0, r1, l1], [r0, l1, l0]]);
        } else {
            out.extend([[r1, l1, l0], [r1, l0, r0]]);
        }
    }
}

fn cross(a: P2, b: P2, p: P2) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(pts: &[P2], width: f64) -> Vec<Seg> {
        pts.windows(2).map(|w| Seg { a: w[0], b: w[1], width: [width; 2], curved: false }).collect()
    }

    /// How many triangles cover a point.
    fn covered(tris: &[[P2; 3]], p: P2) -> usize {
        tris.iter().filter(|t| (0..3).all(|i| cross(t[i], t[(i + 1) % 3], p) > 0.0)).count()
    }

    #[test]
    fn pattern_goes_on_across_vertices() {
        // 23 = 5 periods of 4 and 3 more: dashes of 3 at the ends
        let p = path(&[[0.0, 0.0], [4.0, 0.0], [4.0, 0.0], [4.0, 19.0]], 0.0);
        let d = dash(&p, &[3.0, -1.0], 1.0, 100).unwrap();
        let lens: Vec<f64> = d.iter().map(|r| r.iter().map(Seg::len).sum()).collect();
        assert_eq!(lens, [3.0; 6]);
        assert_eq!((d[1].len(), d[1][0].a, d[1][0].b), (1, [4.0, 0.0], [4.0, 3.0]));
        let d = dash(&p, &[3.0, -1.0], 0.5, 100).unwrap();
        assert_eq!((d[2].len(), d[2][0].a, d[2][0].b, d[2][1].b), (2, [3.75, 0.0], [4.0, 0.0], [4.0, 1.25]));
    }

    #[test]
    fn bad_patterns_are_continuous() {
        let p = path(&[[0.0, 0.0], [100.0, 0.0]], 0.0);
        for (pattern, scale) in [
            (&[][..], 1.0),
            (&[0.0, 0.0], 1.0),
            (&[5.0], 1.0),
            (&[-5.0], 1.0),
            (&[1.0, -1.0], 0.0),
            (&[1.0, -1.0], 1e-300),
            (&[1.0, -1.0], f64::NAN),
            (&[1.0, -1.0], f64::INFINITY),
            (&[f64::NAN, -1.0], 1.0),
            (&[1.0, -1.0], 0.1), // over the budget
            (&[100.0, -50.0], 1.0), // longer than the line
        ] {
            assert!(dash(&p, pattern, scale, 500).is_none(), "{pattern:?} {scale}");
        }
        assert_eq!(dash(&p, &[0.0, -10.0], 1.0, 500).unwrap().len(), 10, "dots");
    }

    #[test]
    fn wide_joints() {
        let area = |tris: &[[P2; 3]]| tris.iter().map(|t| cross(t[0], t[1], t[2]) / 2.0).sum::<f64>();
        let corner = wide_triangles(&path(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], 2.0));
        assert!((area(&corner) - 40.0).abs() < 1e-9, "mitered: the outer square of 1 fills the corner");
        assert_eq!(corner.len(), 4);
        let square = wide_triangles(&path(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]], 2.0));
        assert!((area(&square) - (144.0 - 64.0)).abs() < 1e-9, "closed");
        // a sharp turn is beveled: covered up to the vertex, no spike beyond it
        let sharp = wide_triangles(&path(&[[0.0, 0.0], [10.0, 0.0], [0.0, 1.0]], 2.0));
        assert!(covered(&sharp, [9.9, 0.01]) > 0 && covered(&sharp, [12.0, 0.0]) == 0);
        assert!(wide_triangles(&path(&[[0.0, 0.0], [1.0, 0.0]], f64::INFINITY)).is_empty());
        assert!(wide_triangles(&path(&[[0.0, 0.0], [0.0, 0.0]], 1.0)).is_empty());
    }
}
