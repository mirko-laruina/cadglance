//! Vector export of a tab to PDF and SVG, to scale: white page, hairlines, even-odd fills, and
//! selectable text in Helvetica (one of the standard PDF fonts, so nothing is embedded).

use std::fmt::Write;

use crate::geom::{NO_LAYER, Scene, Xf};
use crate::pick::{apply, eff_layer, inst_xf};
use crate::sheet::{Sheet, Window};
use crate::textlayout::{self, Metrics};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Pdf,
    Svg,
}

/// State of one layer of the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    pub on: bool,
    /// Not `on`, and hides the content of the INSERTs on it too.
    pub frozen: bool,
    /// Colour chosen by the user, replacing the one of the drawing.
    pub color: Option<[u8; 3]>,
}

pub enum Tab<'a> {
    /// The model at 1:`scale`, in the unit of the drawing (millimeters when it declares none).
    Model { scale: f64 },
    /// A layout at 1:1 on its paper.
    Layout { sheet: &'a Sheet, scene: &'a Scene },
}

pub struct Options<'a> {
    pub format: Format,
    /// By layer of the scene; missing layers are shown.
    pub layers: &'a [Layer],
    pub texts: bool,
    pub fills: bool,
}

pub struct Exported {
    pub data: Vec<u8>,
    /// PDF only: characters the standard font does not have, written as "?".
    pub unprintable: usize,
}

const PT_PER_MM: f64 = 72.0 / 25.4;
/// Blank border around the model, so that the lines on its edge are not cut in half.
const MARGIN_MM: f64 = 1.0;
/// Largest page side in PDF units, and largest size of a unit (in points).
const PDF_SIDE: f64 = 14400.0;
const PDF_USER_UNIT: f64 = 75000.0;

pub fn export(model: &Scene, tab: Tab, o: &Options) -> Result<Exported, String> {
    let (page, mm_per_unit, margin, windows) = match &tab {
        Tab::Model { scale } => {
            if !(scale.is_finite() && *scale > 0.0) {
                return Err("The scale must be a positive number".into());
            }
            (model, unit_mm(model.unit) / scale, MARGIN_MM, Vec::new())
        }
        Tab::Layout { sheet, scene } => {
            let windows = sheet.viewports.iter().map(|v| Window::new(v, model.origin, &model.layer_handles, scene.origin));
            (*scene, if sheet.inches { 25.4 } else { 1.0 }, 0.0, windows.collect())
        }
    };
    let [x0, y0, x1, y1] = match &tab {
        Tab::Layout { sheet: Sheet { paper: Some([x0, y0, x1, y1]), .. }, scene } => {
            let [ox, oy] = scene.origin;
            [x0 - ox, y0 - oy, x1 - ox, y1 - oy]
        }
        _ => extents(page, &windows),
    };
    let mut s = mm_per_unit * PT_PER_MM;
    let pad = margin * PT_PER_MM;
    let (mut w, mut h) = ((x1 - x0) * s + 2.0 * pad, (y1 - y0) * s + 2.0 * pad);
    if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
        return Err("Nothing to export".into());
    }
    let mut unit = 1.0;
    if o.format == Format::Pdf && w.max(h) > PDF_SIDE {
        unit = (w.max(h) / PDF_SIDE).ceil();
        if unit > PDF_USER_UNIT {
            return Err(format!("The page is too large for PDF ({:.0} m): use a larger scale number or SVG", w.max(h) / PT_PER_MM / 1000.0));
        }
    }
    (s, w, h) = (s / unit, w / unit, h / unit);
    // scene coordinates to page units, origin bottom left
    let to_page: Xf = [s, 0.0, 0.0, s, pad / unit - x0 * s, pad / unit - y0 * s];

    let mut out = Canvas { format: o.format, height: h, body: String::new(), clips: 0, unprintable: 0 };
    let all = [0.0, 0.0, w, h];
    for win in &windows {
        let [a, b] = [apply(&to_page, win.rect[0], win.rect[1]), apply(&to_page, win.rect[2], win.rect[3])];
        let rect = [a[0], a[1], b[0], b[1]];
        match win.to_page {
            Some(m) => {
                out.open_clip(rect);
                out.scene(model, &mul(&to_page, &m), &win.hidden, rect, o);
                out.close_clip();
            }
            // only the frame of this view can be shown
            None => out.frame(rect),
        }
    }
    out.scene(page, &to_page, &[], all, o);
    let data = match o.format {
        Format::Svg => svg(&out.body, w, h),
        Format::Pdf => pdf(&out.body, w, h, unit),
    };
    Ok(Exported { data, unprintable: out.unprintable })
}

/// The triangles of a fan are written as the polygon they come from: add `t` to `poly`, or start a
/// new polygon with it and return the finished one.
fn add_triangle(poly: &mut Vec<[f32; 2]>, t: [[f32; 2]; 3]) -> Option<Vec<[f32; 2]>> {
    if poly.first() == Some(&t[0]) && poly.last() == Some(&t[1]) {
        poly.push(t[2]);
        None
    } else {
        Some(std::mem::replace(poly, t.to_vec()))
    }
}

/// Millimeters per drawing unit.
fn unit_mm(unit: &str) -> f64 {
    match unit {
        "in" => 25.4,
        "ft" => 304.8,
        "mi" => 1_609_344.0,
        "cm" => 10.0,
        "m" => 1000.0,
        "km" => 1e6,
        "µin" => 2.54e-5,
        "mil" => 0.0254,
        "yd" => 914.4,
        "Å" => 1e-7,
        "nm" => 1e-6,
        "µm" => 1e-3,
        "dm" => 100.0,
        "dam" => 1e4,
        "hm" => 1e5,
        "Gm" => 1e12,
        "au" => 1.495978707e14,
        "ly" => 9.4607304725808e18,
        "pc" => 3.085_677_581_491_367e19,
        "US ft" => 1_200_000.0 / 3937.0,
        "US in" => 100_000.0 / 3937.0,
        "US yd" => 3_600_000.0 / 3937.0,
        "US mi" => 6_336_000_000.0 / 3937.0,
        _ => 1.0,
    }
}

/// Bounds of the drawing: geometry, whole texts and views.
fn extents(scene: &Scene, windows: &[Window]) -> [f64; 4] {
    let mut b = scene.bbox;
    let mut add = |x: f64, y: f64| b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    let ratios = textlayout::style_ratios(&scene.texts, &Helvetica);
    for t in &scene.texts {
        let l = textlayout::layout(t, &scene.styles, &Helvetica, textlayout::text_scale(t, &ratios, &Helvetica));
        let batch = &scene.blocks[t.batch];
        for i in batch.inst_start..batch.inst_start + batch.inst_count {
            let m = inst_xf(scene, i);
            for (u, v) in [(l.bx[0], l.bx[1]), (l.bx[2], l.bx[1]), (l.bx[2], l.bx[3]), (l.bx[0], l.bx[3])] {
                let p = l.local(u, v);
                let [x, y] = apply(&m, p[0], p[1]);
                if !l.glyphs.is_empty() {
                    add(x, y);
                }
            }
        }
    }
    for w in windows {
        add(w.rect[0], w.rect[1]);
        add(w.rect[2], w.rect[3]);
    }
    b
}

/// `a` after `b`.
fn mul(a: &Xf, b: &Xf) -> Xf {
    let [x, y] = apply(a, b[4], b[5]);
    [a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3], x, y]
}

/// Bounds of the transformed box [x0, y0, x1, y1] against `clip`.
fn overlaps(m: &Xf, [x0, y0, x1, y1]: [f64; 4], clip: [f64; 4]) -> bool {
    let c = [apply(m, x0, y0), apply(m, x1, y0), apply(m, x1, y1), apply(m, x0, y1)];
    let lo = |k: usize| c.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
    let hi = |k: usize| c.iter().map(|p| p[k]).fold(f64::MIN, f64::max);
    lo(0) <= clip[2] && hi(0) >= clip[0] && lo(1) <= clip[3] && hi(1) >= clip[1]
}

fn bounds(points: &[f32]) -> [f64; 4] {
    points.chunks_exact(2).fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| {
        let (x, y) = (p[0] as f64, p[1] as f64);
        [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
    })
}

/// Colour of an entity on the white page; same rules as the light theme of the viewers.
fn ink(c: [u8; 3], layer: u16, o: &Options) -> [u8; 3] {
    let c = o.layers.get(layer as usize).and_then(|l| l.color).unwrap_or(c);
    let [r, g, b] = c.map(|v| v as f64 / 255.0);
    if r.min(g).min(b) > 0.85 {
        [20, 23, 26]
    } else if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.7 {
        c.map(|v| (v as f64 * 0.6).round() as u8)
    } else {
        c
    }
}

/// Colour of a vertex or text in instance `i`: its alpha says where the colour comes from.
fn source_color(scene: &Scene, c: &[u8], i: usize) -> [u8; 3] {
    let c = match c[3] {
        0 => &scene.inst_colors[i * 8..],
        1 => &scene.inst_colors[i * 8 + 4..],
        _ => c,
    };
    [c[0], c[1], c[2]]
}

/// Drawing commands of one page, in page units with the origin bottom left.
struct Canvas {
    format: Format,
    height: f64,
    body: String,
    clips: usize,
    unprintable: usize,
}

impl Canvas {
    fn scene(&mut self, scene: &Scene, to_page: &Xf, hidden: &[bool], clip: [f64; 4], o: &Options) {
        let visible = |l: u16| {
            l == NO_LAYER || (o.layers.get(l as usize).is_none_or(|x| x.on) && !hidden.get(l as usize).copied().unwrap_or(false))
        };
        // a view freezes the layers it hides
        let frozen = |l: u16| {
            o.layers.get(l as usize).is_some_and(|x| x.frozen && !x.on) || hidden.get(l as usize).copied().unwrap_or(false)
        };
        let instances = |start: usize, count: usize| {
            (start..start + count).filter(|&i| scene.inst_shown(i, frozen)).map(|i| (i, mul(to_page, &inst_xf(scene, i))))
        };
        if o.fills {
            let hatches = scene.blocks.iter().map(|b| (b, b.fill_start, b.fill_count, true));
            let wide = scene.blocks.iter().map(|b| (b, b.fill_start + b.fill_count, b.wide_count, false));
            for (b, start, count, even_odd) in hatches.chain(wide).filter(|r| r.2 > 0) {
                let pts = &scene.fill_positions[start * 2..(start + count) * 2];
                let local = bounds(pts);
                for (i, m) in instances(b.inst_start, b.inst_count).filter(|(_, m)| overlaps(m, local, clip)) {
                    // one path per colour, even-odd for the holes of hatches; wide polylines may overlap
                    let mut paths: Vec<([u8; 3], String, Vec<[f32; 2]>)> = Vec::new();
                    for (n, t) in pts.chunks_exact(6).enumerate() {
                        let v = start + n * 3;
                        let layer = eff_layer(scene, scene.fill_layers[v], i);
                        if !visible(layer) {
                            continue;
                        }
                        let color = ink(source_color(scene, &scene.fill_colors[v * 4..v * 4 + 4], i), layer, o);
                        let k = paths.iter().position(|p| p.0 == color).unwrap_or_else(|| {
                            paths.push((color, String::new(), Vec::new()));
                            paths.len() - 1
                        });
                        let (_, path, poly) = &mut paths[k];
                        let [a, q, r] = [[t[0], t[1]], [t[2], t[3]], [t[4], t[5]]];
                        if let Some(done) = add_triangle(poly, [a, q, r]) {
                            self.polygon(path, &m, &done);
                        }
                    }
                    for (color, mut path, poly) in paths {
                        self.polygon(&mut path, &m, &poly);
                        self.fill(color, &path, even_odd);
                    }
                }
            }
        }
        for b in scene.blocks.iter().filter(|b| b.vertex_count > 0) {
            let pts = &scene.positions[b.vertex_start * 2..(b.vertex_start + b.vertex_count) * 2];
            let local = bounds(pts);
            for (i, m) in instances(b.inst_start, b.inst_count).filter(|(_, m)| overlaps(m, local, clip)) {
                let (mut path, mut current, mut end) = (String::new(), [0u8; 3], None);
                for (n, s) in pts.chunks_exact(4).enumerate() {
                    let v = b.vertex_start + n * 2;
                    let layer = eff_layer(scene, scene.layers[v], i);
                    if !visible(layer) {
                        continue;
                    }
                    let color = ink(source_color(scene, &scene.colors[v * 4..v * 4 + 4], i), layer, o);
                    if color != current {
                        self.stroke(current, &path);
                        path.clear();
                        (current, end) = (color, None);
                    }
                    if end != Some([s[0], s[1]]) {
                        self.point(&mut path, &m, [s[0], s[1]], 'M');
                    }
                    self.point(&mut path, &m, [s[2], s[3]], 'L');
                    end = Some([s[2], s[3]]);
                }
                self.stroke(current, &path);
            }
        }
        if o.texts {
            let ratios = textlayout::style_ratios(&scene.texts, &Helvetica);
            for t in &scene.texts {
                let l = textlayout::layout(t, &scene.styles, &Helvetica, textlayout::text_scale(t, &ratios, &Helvetica));
                let batch = &scene.blocks[t.batch];
                let (sin, cos) = l.rot.sin_cos();
                let frame: Xf = [cos, sin, l.ob * cos - sin, l.ob * sin + cos, l.anchor[0], l.anchor[1]];
                for (i, m) in instances(batch.inst_start, batch.inst_count) {
                    let layer = eff_layer(scene, t.layer, i);
                    let m = mul(&m, &frame);
                    if !visible(layer) || frozen(t.insert_layer) || !overlaps(&m, l.bx, clip) {
                        continue;
                    }
                    let color = ink(source_color(scene, &t.color, i), layer, o);
                    // glyphs that follow each other become one string; wide gaps are spaces
                    let mut run: Option<(textlayout::Placed, String, f64)> = None;
                    for &g in &l.glyphs {
                        let em = g.k * g.wf;
                        if let Some((first, s, width)) = &mut run {
                            let spaces = (g.u - first.u - *width * em) / (SPACE * em);
                            if g.v == first.v && spaces > -0.01 && spaces < 1000.0 && (spaces - spaces.round()).abs() < 0.01 {
                                s.extend(std::iter::repeat_n(' ', spaces.round() as usize));
                                s.push(g.ch);
                                *width += spaces.round() * SPACE + Helvetica.advance(g.ch).unwrap_or(0.0);
                                continue;
                            }
                        }
                        if let Some(r) = run.take() {
                            self.text(&m, r, color);
                        }
                        run = Some((g, g.ch.to_string(), Helvetica.advance(g.ch).unwrap_or(0.0)));
                    }
                    if let Some(r) = run {
                        self.text(&m, r, color);
                    }
                }
            }
        }
    }

    fn y(&self, y: f64) -> f64 {
        match self.format {
            Format::Pdf => y,
            Format::Svg => self.height - y,
        }
    }

    /// Add a move ('M') or a line ('L') to a path.
    fn point(&self, path: &mut String, m: &Xf, p: [f32; 2], op: char) {
        let [x, y] = apply(m, p[0] as f64, p[1] as f64);
        let (x, y) = (num(x), num(self.y(y)));
        match self.format {
            Format::Pdf => writeln!(path, "{x} {y} {}", if op == 'M' { 'm' } else { 'l' }),
            Format::Svg => write!(path, "{op}{x} {y}"),
        }
        .unwrap();
    }

    fn polygon(&self, path: &mut String, m: &Xf, poly: &[[f32; 2]]) {
        for (i, &p) in poly.iter().enumerate() {
            self.point(path, m, p, if i == 0 { 'M' } else { 'L' });
        }
        if !poly.is_empty() {
            path.push_str(match self.format {
                Format::Pdf => "h\n",
                Format::Svg => "Z",
            });
        }
    }

    fn stroke(&mut self, color: [u8; 3], path: &str) {
        if path.is_empty() {
            return;
        }
        match self.format {
            Format::Pdf => write!(self.body, "{} RG\n{path}S\n", rgb(color)),
            Format::Svg => writeln!(self.body, r#"<path stroke="{}" fill="none" d="{path}"/>"#, hex(color)),
        }
        .unwrap();
    }

    fn fill(&mut self, color: [u8; 3], path: &str, even_odd: bool) {
        if path.is_empty() {
            return;
        }
        match self.format {
            Format::Pdf => write!(self.body, "{} rg\n{path}{}\n", rgb(color), if even_odd { "f*" } else { "f" }),
            Format::Svg => {
                let rule = if even_odd { "evenodd" } else { "nonzero" };
                writeln!(self.body, r#"<path fill="{}" fill-rule="{rule}" d="{path}"/>"#, hex(color))
            }
        }
        .unwrap();
    }

    /// One string starting at glyph `g`; `m` maps the text frame to the page, `width` is in font units.
    fn text(&mut self, m: &Xf, (g, s, width): (textlayout::Placed, String, f64), color: [u8; 3]) {
        // font units (1000 per em) to the page
        let m = mul(m, &[g.k * g.wf, 0.0, 0.0, g.k, g.u, g.v]);
        match self.format {
            Format::Pdf => {
                let mut bytes = String::new();
                for c in s.chars() {
                    match win_ansi(c).unwrap_or_else(|| {
                        self.unprintable += 1;
                        b'?'
                    }) {
                        b @ (b'(' | b')' | b'\\') => bytes.extend(['\\', b as char]),
                        b @ 32..=126 => bytes.push(b as char),
                        b => write!(bytes, "\\{b:03o}").unwrap(),
                    }
                }
                let [a, b, c, d] = [m[0], m[1], m[2], m[3]].map(|v| v * 1000.0);
                let [a, b, c, d] = [a, b, c, d].map(matrix_num);
                writeln!(self.body, "BT {} rg /F1 1 Tf {a} {b} {c} {d} {} {} Tm ({bytes}) Tj ET", rgb(color), num(m[4]), num(m[5]))
            }
            Format::Svg => {
                // the y axis of the page and of the glyphs both point down in SVG
                let [a, b, c, d] = [m[0], -m[1], -m[2], m[3]].map(matrix_num);
                let s = s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
                writeln!(
                    self.body,
                    r#"<text transform="matrix({a} {b} {c} {d} {} {})" fill="{}" textLength="{width}" lengthAdjust="spacingAndGlyphs">{s}</text>"#,
                    num(m[4]),
                    num(self.height - m[5]),
                    hex(color)
                )
            }
        }
        .unwrap();
    }

    fn open_clip(&mut self, [x0, y0, x1, y1]: [f64; 4]) {
        let (w, h) = (num(x1 - x0), num(y1 - y0));
        match self.format {
            Format::Pdf => writeln!(self.body, "q {} {} {w} {h} re W n", num(x0), num(y0)),
            Format::Svg => {
                let id = self.clips;
                writeln!(
                    self.body,
                    r#"<clipPath id="view{id}"><rect x="{}" y="{}" width="{w}" height="{h}"/></clipPath><g clip-path="url(#view{id})">"#,
                    num(x0),
                    num(self.height - y1)
                )
            }
        }
        .unwrap();
        self.clips += 1;
    }

    fn close_clip(&mut self) {
        self.body.push_str(match self.format {
            Format::Pdf => "Q\n",
            Format::Svg => "</g>\n",
        });
    }

    fn frame(&mut self, [x0, y0, x1, y1]: [f64; 4]) {
        let mut path = String::new();
        self.polygon(&mut path, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| p.map(|v| v as f32)));
        self.stroke([150, 150, 150], &path);
    }
}

/// Coordinate with 3 decimals (under a micrometer at full scale), without trailing zeros.
fn num(v: f64) -> String {
    trim(format!("{v:.3}"))
}

/// Coefficient of a text matrix: small for small texts.
fn matrix_num(v: f64) -> String {
    trim(format!("{v:.8}"))
}

fn trim(s: String) -> String {
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn rgb(c: [u8; 3]) -> String {
    let [r, g, b] = c.map(|v| num(v as f64 / 255.0));
    format!("{r} {g} {b}")
}

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn svg(body: &str, w: f64, h: f64) -> Vec<u8> {
    let (wmm, hmm) = (num(w / PT_PER_MM), num(h / PT_PER_MM));
    let (w, h) = (num(w), num(h));
    format!(
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{wmm}mm" height="{hmm}mm" viewBox="0 0 {w} {h}" xml:space="preserve" font-family="Helvetica, Arial, sans-serif" font-size="1000">
<style>path{{stroke-width:1px;vector-effect:non-scaling-stroke}}</style>
<rect width="{w}" height="{h}" fill="#ffffff"/>
{body}</svg>
"##
    )
    .into_bytes()
}

/// One page, uncompressed; `unit` is the size of a page unit in points.
fn pdf(body: &str, w: f64, h: f64, unit: f64) -> Vec<u8> {
    let user_unit = if unit > 1.0 { format!(" /UserUnit {unit}") } else { String::new() };
    // hairlines
    let content = format!("0 w\n{body}");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}]{user_unit} /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
            num(w),
            num(h)
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
    ];
    let mut out = String::from("%PDF-1.6\n");
    let mut xref = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, o) in objects.iter().enumerate() {
        writeln!(xref, "{:010} 00000 n ", out.len()).unwrap();
        write!(out, "{} 0 obj\n{o}\nendobj\n", i + 1).unwrap();
    }
    let start = out.len();
    write!(out, "{xref}trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n", objects.len() + 1).unwrap();
    out.into_bytes()
}

/// Code of a character in the WinAnsi encoding of PDF.
fn win_ansi(c: char) -> Option<u8> {
    const HIGH: &str = "€\0‚ƒ„…†‡ˆ‰Š‹Œ\0Ž\0\0‘’“”•–—˜™š›œ\0žŸ";
    match c {
        ' '..='~' | '\u{a0}'..='\u{ff}' => Some(c as u8),
        // signs of CAD texts that look like one the font has
        '\u{2300}' | '\u{2205}' => Some(0xd8),
        '\u{2212}' => Some(b'-'),
        '\0' => None,
        _ => HIGH.chars().position(|h| h == c).map(|i| 128 + i as u8),
    }
}

/// Advances of Helvetica for the WinAnsi codes 32..=255, in thousandths of the size.
#[rustfmt::skip]
const WIDTHS: [u16; 224] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584, 0,
    556, 0, 222, 556, 333, 1000, 556, 556, 333, 1000, 667, 333, 1000, 0, 611, 0,
    0, 222, 222, 333, 333, 350, 556, 1000, 333, 1000, 500, 333, 944, 0, 500, 667,
    278, 333, 556, 556, 556, 556, 260, 556, 333, 737, 370, 556, 584, 333, 737, 333,
    400, 584, 333, 333, 333, 556, 537, 278, 333, 333, 365, 556, 834, 834, 834, 611,
    667, 667, 667, 667, 667, 667, 1000, 722, 667, 667, 667, 667, 278, 278, 278, 278,
    722, 722, 778, 778, 778, 778, 778, 584, 778, 722, 722, 722, 722, 667, 667, 611,
    556, 556, 556, 556, 556, 556, 889, 500, 556, 556, 556, 556, 278, 278, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 584, 611, 556, 556, 556, 556, 500, 556, 500,
];
const SPACE: f64 = 278.0;

/// The metrics of the font of the exported texts, the same on every machine.
/// shortcut: one font, without Greek and other scripts in PDF; embed a font when that matters.
struct Helvetica;

impl Metrics for Helvetica {
    fn advance(&self, ch: char) -> Option<f64> {
        // not allowed in XML either
        if ch.is_control() || matches!(ch, '\u{fffe}' | '\u{ffff}') {
            return None;
        }
        // a missing character still takes room: SVG viewers draw it with another font
        Some(win_ansi(ch).map_or(556.0, |b| WIDTHS[b as usize - 32] as f64))
    }
    fn fallback_advance(&self) -> f64 {
        SPACE
    }
    fn cap(&self) -> f64 {
        718.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fans_become_polygons() {
        let [a, b, c, d, e] = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [1.0, 1.0]];
        let mut poly = Vec::new();
        assert_eq!(add_triangle(&mut poly, [a, b, c]), Some(vec![]));
        assert_eq!(add_triangle(&mut poly, [a, c, d]), None);
        assert_eq!(add_triangle(&mut poly, [e, b, c]), Some(vec![a, b, c, d]), "a hole starts its own loop");
    }

    #[test]
    fn characters_of_the_standard_font() {
        assert_eq!(['A', '°', '€', '⌀', 'Ω'].map(win_ansi), [Some(65), Some(176), Some(128), Some(216), None]);
        assert_eq!(Helvetica.advance('A'), Some(667.0));
    }
}
