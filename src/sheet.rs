//! Paper space layouts: the paper, and the views of the model placed on it.

use crate::drawing::Drawing;
use crate::entities::{Kind, P2};
use crate::geom::Xf;
use crate::pick::apply;

/// Bits of the viewport status.
const PERSPECTIVE: u32 = 0x1;
const OFF: u32 = 0x20000;

#[derive(Debug, Clone, PartialEq)]
pub struct Sheet {
    pub name: String,
    /// Block with the content of the sheet, to build its scene.
    pub block: u64,
    /// Edges of the paper (x0, y0, x1, y1). None: the file has no usable size.
    pub paper: Option<[f64; 4]>,
    /// The units of the paper are inches, not millimeters.
    pub inches: bool,
    pub viewports: Vec<SheetView>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SheetView {
    /// Frame on the paper (x0, y0, x1, y1).
    pub rect: [f64; 4],
    /// Model to paper. None: only the frame can be shown (3D view, view turned off or not decoded).
    pub to_paper: Option<Xf>,
    /// Handles of the layers hidden in this view only.
    pub frozen_layers: Vec<u64>,
}

/// The layouts to show, in the order of the file. Empty layouts are left out.
pub fn sheets(d: &Drawing) -> Vec<Sheet> {
    let mut out = Vec::new();
    for l in &d.layouts {
        let Some(b) = d.blocks.get(&l.block_record) else { continue };
        if b.name.eq_ignore_ascii_case("*Model_Space") {
            continue;
        }
        let views = b.entities.iter().filter_map(|h| d.entities.get(h)).filter_map(|e| view(&e.kind));
        // The first viewport of a layout is the sheet itself.
        let viewports: Vec<SheetView> = views.skip(1).filter(|v| v.rect.iter().all(|x| x.is_finite())).collect();
        let is_viewport = |h: &u64| matches!(d.entities.get(h).map(|e| &e.kind), Some(Kind::Viewport { .. }));
        if viewports.is_empty() && b.entities.iter().all(is_viewport) {
            continue;
        }
        let [x0, y0, x1, y1] = l.limits;
        let usable = l.limits.iter().all(|v| v.is_finite()) && x1 > x0 && y1 > y0;
        out.push(Sheet { name: l.name.clone(), block: b.handle, paper: usable.then_some(l.limits), inches: l.inches, viewports });
    }
    out
}

fn view(k: &Kind) -> Option<SheetView> {
    let Kind::Viewport {
        center: c, width, height, target, direction: dir, view_center, view_height, twist, status, frozen_layers, ..
    } = k
    else {
        return None;
    };
    let from_above = dir[2] > 0.0 && dir[0].hypot(dir[1]) < 1e-6 * dir[2];
    let scale = height / view_height;
    let shown = from_above && status & (PERSPECTIVE | OFF) == 0 && scale.is_finite() && scale > 0.0;
    let to_paper = shown.then(|| {
        let (sin, cos) = (scale * twist.sin(), scale * twist.cos());
        let [tx, ty] = *target;
        [
            cos,
            sin,
            -sin,
            cos,
            c[0] - scale * view_center[0] - cos * tx + sin * ty,
            c[1] - scale * view_center[1] - sin * tx - cos * ty,
        ]
    });
    let to_paper = to_paper.filter(|m: &Xf| m.iter().all(|x| x.is_finite()));
    let rect = [c[0] - width / 2.0, c[1] - height / 2.0, c[0] + width / 2.0, c[1] + height / 2.0];
    Some(SheetView { rect, to_paper, frozen_layers: frozen_layers.clone() })
}

/// A view on an open sheet, in the coordinates of the two scenes (relative to their origins).
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub rect: [f64; 4],
    /// Model scene to sheet scene. None: only the frame is shown.
    pub to_page: Option<Xf>,
    /// By layer of the scene: hidden in this view only.
    pub hidden: Vec<bool>,
}

impl Window {
    /// `layers` are the handles of the layers of the scenes, in their order.
    pub fn new(v: &SheetView, model_origin: P2, layers: &[u64], page_origin: P2) -> Window {
        let ([mx, my], [px, py]) = (model_origin, page_origin);
        let to_page = v.to_paper.map(|m| {
            let [x, y] = apply(&m, mx, my);
            [m[0], m[1], m[2], m[3], x - px, y - py]
        });
        let [x0, y0, x1, y1] = v.rect;
        Window {
            rect: [x0 - px, y0 - py, x1 - px, y1 - py],
            to_page,
            hidden: layers.iter().map(|h| v.frozen_layers.contains(h)).collect(),
        }
    }

    pub fn contains(&self, p: P2) -> bool {
        let [x0, y0, x1, y1] = self.rect;
        (x0..=x1).contains(&p[0]) && (y0..=y1).contains(&p[1])
    }
}

/// The view of the model at a point of the sheet: the one drawn last.
pub fn window_at(windows: &[Window], p: P2) -> Option<usize> {
    windows.iter().rposition(|w| w.to_page.is_some() && w.contains(p))
}

pub fn inverse(m: &Xf) -> Xf {
    let det = m[0] * m[3] - m[1] * m[2];
    let [a, b, c, d] = [m[3] / det, -m[1] / det, -m[2] / det, m[0] / det];
    [a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])]
}

/// What a measurement on a sheet refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measured {
    /// The model, and the drawn line matches the real distance.
    Model,
    /// The model, through views that do not line up: the drawn line does not match.
    AcrossViews,
    /// The paper.
    Paper,
    /// The paper, but some points are on the model.
    Mixed,
}

/// The points to measure: on the model when all of them are inside views, else on the paper.
/// `tol` is the distance on the paper under which two views count as aligned.
pub fn measured_points(windows: &[Window], pts: &[P2], tol: f64) -> (Vec<P2>, Measured) {
    let maps: Vec<Xf> = pts.iter().filter_map(|p| windows[window_at(windows, *p)?].to_page).collect();
    if maps.len() < pts.len() || pts.is_empty() {
        return (pts.to_vec(), if maps.is_empty() { Measured::Paper } else { Measured::Mixed });
    }
    let model: Vec<P2> = maps.iter().zip(pts).map(|(m, p)| apply(&inverse(m), p[0], p[1])).collect();
    let aligned = model.iter().zip(pts).all(|(q, p)| {
        let r = apply(&maps[0], q[0], q[1]);
        (r[0] - p[0]).hypot(r[1] - p[1]) <= tol
    });
    (model, if aligned { Measured::Model } else { Measured::AcrossViews })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(x0: f64, to_page: Option<Xf>) -> Window {
        Window { rect: [x0, 0.0, x0 + 10.0, 10.0], to_page, hidden: vec![] }
    }

    #[test]
    fn measures_the_model_through_the_views() {
        // scale 1:10; the second view continues the first, the third is 1:5, the fourth is turned by 90 degrees
        let a = [0.1, 0.0, 0.0, 0.1, 0.0, 0.0];
        let w = [
            window(0.0, Some(a)),
            window(20.0, Some(a)),
            window(40.0, Some([0.2, 0.0, 0.0, 0.2, 40.0, 0.0])),
            window(60.0, Some([0.0, 0.1, -0.1, 0.0, 70.0, 0.0])),
            window(80.0, None),
        ];
        let run = |p: P2, q: P2| {
            let (m, kind) = measured_points(&w, &[p, q], 1e-3);
            (((m[1][0] - m[0][0]).hypot(m[1][1] - m[0][1]) * 1e6).round() / 1e6, kind)
        };
        assert_eq!(run([1.0, 1.0], [4.0, 5.0]), (50.0, Measured::Model));
        assert_eq!(run([1.0, 1.0], [21.0, 1.0]), (200.0, Measured::Model));
        assert_eq!(run([1.0, 0.0], [44.0, 0.0]), (10.0, Measured::AcrossViews));
        assert_eq!(run([61.0, 1.0], [61.0, 6.0]), (50.0, Measured::Model));
        assert_eq!(run([1.0, 1.0], [61.0, 1.0]).1, Measured::AcrossViews);
        assert_eq!(run([15.0, 1.0], [15.0, 4.0]), (3.0, Measured::Paper));
        assert_eq!(run([15.0, 1.0], [5.0, 1.0]), (10.0, Measured::Mixed));
        assert_eq!(run([81.0, 1.0], [81.0, 4.0]), (3.0, Measured::Paper));
    }
}
