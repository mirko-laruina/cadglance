//! Paper space layouts: the paper, and the views of the model placed on it.

use crate::drawing::Drawing;
use crate::entities::Kind;
use crate::geom::Xf;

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
        let viewports: Vec<SheetView> = views.skip(1).collect();
        let is_viewport = |h: &u64| matches!(d.entities.get(h).map(|e| &e.kind), Some(Kind::Viewport { .. }));
        if viewports.is_empty() && b.entities.iter().all(is_viewport) {
            continue;
        }
        let [x0, y0, x1, y1] = l.limits;
        let usable = l.limits.iter().all(|v| v.is_finite()) && x1 > x0 && y1 > y0;
        out.push(Sheet { name: l.name.clone(), block: b.handle, paper: usable.then_some(l.limits), viewports });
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
    let rect = [c[0] - width / 2.0, c[1] - height / 2.0, c[0] + width / 2.0, c[1] + height / 2.0];
    Some(SheetView { rect, to_paper, frozen_layers: frozen_layers.clone() })
}
