//! Loads a small drawing written here bit by bit, from the ODA spec, in the 2000 format (AC1015).

use cadglance::crc::crc8;
use cadglance::drawing::Drawing;
use cadglance::entities::{Kind, Text};
use cadglance::export::{Format, Layer, Options, Tab, export};
use cadglance::geom::Scene;
use cadglance::info::entity_details;
use cadglance::pick::{Picker, SnapKind, apply};
use cadglance::sheet::{Window, sheets};

const LAYER: u64 = 0x10;
const MODEL_SPACE: u64 = 0x20;
const LINE: u64 = 0x21;
const CIRCLE: u64 = 0x22;
const INSERT: u64 = 0x23;
const DOOR: u64 = 0x30;
const DOOR_LINE: u64 = 0x31;
const PAPER_SPACE: u64 = 0x40;
const SHEET_VIEW: u64 = 0x41;
const PLAN_VIEW: u64 = 0x42;
const SIDE_VIEW: u64 = 0x43;
const LAYOUT: u64 = 0x50;
const EMPTY_SPACE: u64 = 0x51;
const EMPTY_LAYOUT: u64 = 0x52;

// The second drawing, with `LAYER` and `MODEL_SPACE` too.
const DIMSTYLE: u64 = 0x18;
const LEADER: u64 = 0x21;
const CURVED_LEADER: u64 = 0x22;
const MLINE: u64 = 0x23;
const TOLERANCE: u64 = 0x24;
const POLYLINE: u64 = 0x25;
const VERTEX: u64 = 0x26; // and the next 3
const SEQEND: u64 = 0x2A;

// The third drawing, with `LAYER` and `MODEL_SPACE` too.
const LTYPE: u64 = 0x08;
const DASHED: u64 = 0x21;
const WIDE: u64 = 0x22;
const RING: u64 = 0x23;

/// Bit writer (spec ch. 2), most significant bit first.
#[derive(Default)]
struct Bits(Vec<bool>);

impl Bits {
    fn raw(&mut self, v: u8, n: usize) {
        self.0.extend((0..n).rev().map(|i| v >> i & 1 == 1));
    }
    fn bytes(&mut self, b: &[u8]) {
        b.iter().for_each(|&x| self.raw(x, 8));
    }
    fn b(&mut self, v: bool) {
        self.0.push(v);
    }
    fn bs(&mut self, v: u16) {
        self.raw(0, 2);
        self.bytes(&v.to_le_bytes());
    }
    fn bl(&mut self, v: u32) {
        self.raw(0, 2);
        self.bytes(&v.to_le_bytes());
    }
    fn rd(&mut self, v: f64) {
        self.bytes(&v.to_le_bytes());
    }
    fn bd(&mut self, v: f64) {
        self.raw(0, 2);
        self.rd(v);
    }
    /// DD, written in full (code 11).
    fn dd(&mut self, v: f64) {
        self.raw(3, 2);
        self.rd(v);
    }
    fn h(&mut self, code: u8, handle: u64) {
        let n = if handle == 0 { 0 } else { 1 };
        self.raw(code << 4 | n, 8);
        self.bytes(&[handle as u8][..n as usize]);
    }
    fn tv(&mut self, s: &str) {
        self.bs(s.len() as u16);
        self.bytes(s.as_bytes());
    }
    fn into_bytes(self) -> Vec<u8> {
        self.0.chunks(8).map(|c| c.iter().enumerate().fold(0, |a, (i, &b)| a | (b as u8) << (7 - i))).collect()
    }
}

/// Object record (spec 20.1): size, type, data size in bits, handle, no EED, data, handles, CRC.
fn object(kind: u16, handle: u64, data: Bits, handles: Bits) -> Vec<u8> {
    let mut head = Bits::default();
    head.h(0, handle);
    head.bs(0);
    let mut o = Bits::default();
    o.bs(kind);
    let data_bits = o.0.len() + 32 + head.0.len() + data.0.len();
    o.bytes(&(data_bits as u32).to_le_bytes());
    o.0.extend(head.0.into_iter().chain(data.0).chain(handles.0));
    let body = o.into_bytes();
    let mut out = (body.len() as u16).to_le_bytes().to_vec();
    out.extend(body);
    let crc = crc8(0xC0C1, &out);
    out.extend(crc.to_le_bytes());
    out
}

/// Linetype with a dash of 6 and a gap of 2.
fn ltype() -> Vec<u8> {
    let mut d = Bits::default();
    d.bl(0); // reactors
    d.tv("DASHED");
    d.b(false);
    d.bs(0);
    d.b(false);
    d.tv("__ __");
    d.bd(8.0);
    d.bytes(&[b'A', 2]);
    for length in [6.0, -2.0] {
        d.bd(length);
        d.bs(0); // no shape
        [0.0; 2].into_iter().for_each(|v| d.rd(v)); // offset
        [1.0, 0.0].into_iter().for_each(|v| d.bd(v)); // scale, rotation
        d.bs(0);
    }
    d.bytes(&[0; 256]); // texts
    let mut h = Bits::default();
    [(4, 0), (3, 0), (5, 0)].into_iter().for_each(|(c, v)| h.h(c, v));
    object(57, LTYPE, d, h)
}

fn layer(handle: u64, name: &str, color: u16, linetype: u64) -> Vec<u8> {
    let mut d = Bits::default();
    d.bl(0); // reactors
    d.tv(name);
    d.b(false);
    d.bs(0);
    d.b(false);
    d.bs(0); // flags
    d.bs(color);
    let mut h = Bits::default();
    [(4, 0), (3, 0), (5, 0), (5, 0), (5, linetype)].into_iter().for_each(|(c, v)| h.h(c, v));
    object(51, handle, d, h)
}

fn block(handle: u64, name: &str, first: u64, last: u64) -> Vec<u8> {
    let mut d = Bits::default();
    d.bl(0); // reactors
    d.tv(name);
    d.b(false);
    d.bs(0);
    d.b(false);
    d.raw(0, 5); // anonymous, has attdefs, xref, overlaid, loaded
    [0.0; 3].into_iter().for_each(|v| d.bd(v)); // base point
    d.tv(""); // xref path
    d.bytes(&[0]); // no insert counts
    d.tv(""); // description
    d.bl(0); // preview size
    let mut h = Bits::default();
    // owner, dictionary, NULL, BLOCK, first, last, ENDBLK, layout
    [(4, 0), (3, 0), (5, 0), (3, 0), (4, first), (4, last), (3, 0), (5, 0)].into_iter().for_each(|(c, v)| h.h(c, v));
    object(49, handle, d, h)
}

/// Entity on `LAYER`: common data (spec 20.4.1), its own data, common handles, its own handles.
fn entity(kind: u16, handle: u64, owner: u64, next: u64, own: Bits, own_handles: &[(u8, u64)]) -> Vec<u8> {
    let mut d = Bits::default();
    d.b(false); // no graphics
    d.raw(0, 2); // the owner handle is stored
    d.bl(0); // reactors
    d.b(false); // previous and next are stored
    d.bs(256); // color by layer
    d.bd(1.0); // linetype scale
    d.raw(0, 4); // linetype and plot style by layer
    d.bs(0); // visible
    d.bytes(&[29]); // line weight by layer
    d.0.extend(own.0);
    let mut h = Bits::default();
    [(4, owner), (3, 0), (4, 0), (4, next), (5, LAYER)].into_iter().for_each(|(c, v)| h.h(c, v));
    own_handles.iter().for_each(|&(c, v)| h.h(c, v));
    object(kind, handle, d, h)
}

fn line(handle: u64, owner: u64, next: u64, a: [f64; 2], b: [f64; 2]) -> Vec<u8> {
    let mut d = Bits::default();
    d.b(true); // z is 0
    d.rd(a[0]);
    d.dd(b[0]);
    d.rd(a[1]);
    d.dd(b[1]);
    d.b(true); // thickness 0
    d.b(true); // extrusion 0,0,1
    entity(19, handle, owner, next, d, &[])
}

fn circle(handle: u64, owner: u64, next: u64, center: [f64; 2], radius: f64) -> Vec<u8> {
    let mut d = Bits::default();
    [center[0], center[1], 0.0, radius].into_iter().for_each(|v| d.bd(v));
    d.b(true);
    d.b(true);
    entity(18, handle, owner, next, d, &[])
}

fn insert(handle: u64, owner: u64, block: u64, at: [f64; 2]) -> Vec<u8> {
    let mut d = Bits::default();
    [at[0], at[1], 0.0].into_iter().for_each(|v| d.bd(v));
    d.raw(3, 2); // scale 1,1,1
    [0.0, 0.0, 0.0, 1.0].into_iter().for_each(|v| d.bd(v)); // rotation, extrusion
    d.b(false); // no attributes
    entity(7, handle, owner, 0, d, &[(5, block)])
}

/// Closed polyline with a bulge and the two widths of each vertex, or open with one width.
fn lwpolyline(handle: u64, next: u64, pts: &[[f64; 2]], width: Result<f64, &[(f64, [f64; 2])]>) -> Vec<u8> {
    let mut d = Bits::default();
    let n = pts.len() as u32;
    match width {
        Ok(w) => {
            d.bs(4);
            d.bd(w);
            d.bl(n);
        }
        Err(_) => {
            d.bs(512 | 32 | 16);
            [n; 3].into_iter().for_each(|v| d.bl(v)); // points, bulges, widths
        }
    }
    pts[0].into_iter().for_each(|v| d.rd(v));
    pts[1..].iter().flatten().for_each(|&v| d.dd(v));
    let sides = width.err().unwrap_or_default();
    sides.iter().for_each(|s| d.bd(s.0));
    sides.iter().flat_map(|s| s.1).for_each(|v| d.bd(v));
    entity(77, handle, MODEL_SPACE, next, d, &[])
}

/// Dimension style at scale 2, up to the text height: arrows of 2.5 and texts of 3.5, before the scale.
fn dim_style() -> Vec<u8> {
    let mut d = Bits::default();
    d.bl(0); // reactors
    d.tv("NOTES");
    d.b(false);
    d.bs(0);
    d.b(false);
    d.tv(""); // DIMPOST, DIMAPOST
    d.tv("");
    [2.0, 2.5].into_iter().for_each(|v| d.bd(v));
    [0.0; 7].into_iter().for_each(|v| d.bd(v)); // DIMEXO to DIMTM
    d.raw(0, 6); // DIMTOL to DIMSE2
    [0; 3].into_iter().for_each(|v| d.bs(v)); // DIMTAD, DIMZIN, DIMAZIN
    d.bd(3.5);
    object(69, DIMSTYLE, d, Bits::default())
}

fn point(d: &mut Bits, p: [f64; 2]) {
    [p[0], p[1], 7.0].into_iter().for_each(|v| d.bd(v)); // seen in plan, z does not count
}

fn leader(handle: u64, next: u64, pts: &[[f64; 2]], spline: bool, arrow: bool) -> Vec<u8> {
    let mut d = Bits::default();
    d.b(false);
    d.bs(3); // no annotation
    d.bs(spline as u16);
    d.bl(pts.len() as u32);
    pts.iter().for_each(|&p| point(&mut d, p));
    [0.0; 15].into_iter().for_each(|v| d.bd(v)); // origin, extrusion, x direction, offsets to the block and the annotation
    [0.0; 2].into_iter().for_each(|v| d.bd(v)); // text box
    d.b(false);
    d.b(arrow);
    d.bs(0);
    d.raw(0, 2);
    entity(45, handle, MODEL_SPACE, next, d, &[(5, 0), (5, DIMSTYLE)])
}

/// Closed square of 10 at (100, 0) with a second line 1 inside, cut from 3 to 5 on the first side.
fn mline(next: u64) -> Vec<u8> {
    let mut d = Bits::default();
    d.bd(1.0); // scale
    d.bytes(&[0]); // justification
    [100.0, 0.0, 0.0, 0.0, 0.0, 1.0].into_iter().for_each(|v| d.bd(v)); // base point, extrusion
    d.bs(3); // has vertices, closed
    d.bytes(&[2]); // lines
    d.bs(4);
    let sides = [
        ([100.0, 0.0], [1.0, 0.0], [1.0, 1.0]),
        ([110.0, 0.0], [0.0, 1.0], [-1.0, 1.0]),
        ([110.0, 10.0], [-1.0, 0.0], [-1.0, -1.0]),
        ([100.0, 10.0], [0.0, -1.0], [1.0, -1.0]),
    ];
    for (i, (p, dir, miter)) in sides.into_iter().enumerate() {
        [p, dir, miter].into_iter().for_each(|v| point(&mut d, v));
        let inner: &[f64] = if i == 0 { &[1.0, 0.0, 3.0, 5.0] } else { &[1.0, 0.0] };
        for params in [&[0.0, 0.0], inner] {
            d.bs(params.len() as u16);
            params.iter().for_each(|&v| d.bd(v));
            d.bs(0); // no area fill
        }
    }
    entity(47, MLINE, MODEL_SPACE, next, d, &[(5, 0)])
}

/// Reads upwards from (150, 0).
fn tolerance(next: u64) -> Vec<u8> {
    let mut d = Bits::default();
    [150.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].into_iter().for_each(|v| d.bd(v)); // point, x direction, extrusion
    d.tv("{\\Fgdt;j}%%v0.1%%v%%vA");
    entity(46, TOLERANCE, MODEL_SPACE, next, d, &[(5, DIMSTYLE)])
}

/// Closed 3D polyline; the flag of a vertex is 16 for a control point of its spline.
fn polyline_3d(vertices: [(u8, [f64; 2]); 4]) -> Vec<(u64, Vec<u8>)> {
    let mut d = Bits::default();
    d.bytes(&[0, 1]); // no spline type, closed
    let mut out = vec![(
        POLYLINE,
        entity(16, POLYLINE, MODEL_SPACE, 0, d, &[(4, VERTEX), (4, VERTEX + 3), (3, SEQEND)]),
    )];
    for ((flags, p), handle) in vertices.into_iter().zip(VERTEX..) {
        let mut d = Bits::default();
        d.bytes(&[flags]);
        point(&mut d, p);
        let next = if handle == VERTEX + 3 { 0 } else { handle + 1 };
        out.push((handle, entity(11, handle, POLYLINE, next, d, &[])));
    }
    out.push((SEQEND, entity(6, SEQEND, POLYLINE, 0, Bits::default(), &[])));
    out
}

/// Viewport of 200 x 100 at (150, 100) on the paper, 1:10, turned by 90 degrees, with `LAYER` hidden.
fn viewport(handle: u64, next: u64, direction: [f64; 3]) -> Vec<u8> {
    let mut d = Bits::default();
    [150.0, 100.0, 0.0, 200.0, 100.0].into_iter().for_each(|v| d.bd(v)); // center, size
    [50.0, 20.0, 0.0].into_iter().for_each(|v| d.bd(v)); // target
    direction.into_iter().for_each(|v| d.bd(v));
    d.bd(std::f64::consts::FRAC_PI_2); // twist
    d.bd(1000.0); // view height
    [50.0, 0.0, 0.0, 0.0].into_iter().for_each(|v| d.bd(v)); // lens, clip planes, snap angle
    [30.0, 40.0].into_iter().for_each(|v| d.rd(v)); // view center
    [0.0; 6].into_iter().for_each(|v| d.rd(v)); // snap base, snap and grid spacing
    d.bs(100); // circle zoom
    d.bl(1); // frozen layers
    d.bl(0x8060); // status
    d.tv(""); // style sheet
    d.bytes(&[0]); // render mode
    d.raw(0, 2);
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0].into_iter().for_each(|v| d.bd(v)); // UCS, elevation
    d.bs(0);
    entity(34, handle, PAPER_SPACE, next, d, &[(5, LAYER), (5, 0)])
}

/// Layout on a 420 x 297 paper, with margins of 10.
fn layout(handle: u64, name: &str, tab: u32, block: u64) -> Vec<u8> {
    let mut d = Bits::default();
    d.bl(0); // reactors
    d.tv(""); // page setup
    d.tv(""); // printer
    d.bs(0);
    [10.0, 10.0, 10.0, 10.0, 297.0, 420.0].into_iter().for_each(|v| d.bd(v)); // margins, paper size
    d.tv("A3");
    [0.0; 2].into_iter().for_each(|v| d.bd(v)); // plot origin
    [1, 1, 5].into_iter().for_each(|v| d.bs(v)); // mm, turned by 90 degrees, plot the layout
    [0.0; 4].into_iter().for_each(|v| d.bd(v)); // plot window
    d.tv(""); // plot view
    [1.0; 2].into_iter().for_each(|v| d.bd(v)); // plot scale
    d.tv(""); // style sheet
    d.bs(16);
    [1.0, 0.0, 0.0].into_iter().for_each(|v| d.bd(v)); // scale factor, image origin
    d.tv(name);
    d.bl(tab);
    d.bs(1);
    [0.0; 3].into_iter().for_each(|v| d.bd(v)); // UCS origin
    [-10.0, -10.0, 410.0, 287.0].into_iter().for_each(|v| d.rd(v)); // limits
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0].into_iter().for_each(|v| d.bd(v)); // insertion point, UCS axes, elevation
    d.bs(0);
    [0.0; 6].into_iter().for_each(|v| d.bd(v)); // extents
    let mut h = Bits::default();
    // owner, dictionary, block, last viewport, two UCS
    [(4, 0), (3, 0), (4, block), (4, 0), (5, 0), (5, 0)].into_iter().for_each(|(c, v)| h.h(c, v));
    object(82, handle, d, h)
}

/// Header variables of the 2000 format up to INSUNITS (spec ch. 9), as type and count. Only INSUNITS has a meaning here.
fn header(insunits: u16) -> Vec<u8> {
    let mut d = Bits::default();
    let space = "d9 R4 d10 h2 s h d18";
    let fields = format!(
        "d4 t4 l2 h b20 s27 d21 t l8 s h6 d {space} {space} t2 d9 b6 s3 d9 b s b4 s14 b2 s4 b s h5 s2 h13 s2 t2 h3 l"
    );
    for f in fields.split(' ') {
        for _ in 0..f[1..].parse().unwrap_or(1) {
            match &f[..1] {
                "b" => d.b(true),
                "s" => d.bs(3),
                "l" => d.bl(7),
                "d" => d.bd(1.5),
                "R" => d.rd(1.5),
                "t" => d.tv("ab"),
                _ => d.h(5, 1),
            }
        }
    }
    d.bs(insunits);
    d.bs(0); // CEPSNTYPE
    let data = d.into_bytes();
    let mut out = vec![0xCF, 0x7B, 0x1F, 0x23, 0xFD, 0xDE, 0x38, 0xA9, 0x5F, 0x7C, 0x68, 0xB8, 0x4E, 0x6D, 0x33, 0x5F];
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

fn drawing() -> Vec<u8> {
    file(vec![
        (LAYER, layer(LAYER, "WALLS", 1, 0)),
        (MODEL_SPACE, block(MODEL_SPACE, "*Model_Space", LINE, INSERT)),
        (LINE, line(LINE, MODEL_SPACE, CIRCLE, [0.0, 0.0], [100.0, 50.0])),
        (CIRCLE, circle(CIRCLE, MODEL_SPACE, INSERT, [40.0, 30.0], 12.5)),
        (INSERT, insert(INSERT, MODEL_SPACE, DOOR, [200.0, 10.0])),
        (DOOR, block(DOOR, "DOOR", DOOR_LINE, DOOR_LINE)),
        (DOOR_LINE, line(DOOR_LINE, DOOR, 0, [0.0, 0.0], [0.0, 9.0])),
        (PAPER_SPACE, block(PAPER_SPACE, "*Paper_Space", SHEET_VIEW, SIDE_VIEW)),
        (SHEET_VIEW, viewport(SHEET_VIEW, PLAN_VIEW, [0.0, 0.0, 1.0])),
        (PLAN_VIEW, viewport(PLAN_VIEW, SIDE_VIEW, [0.0, 0.0, 1.0])),
        (SIDE_VIEW, viewport(SIDE_VIEW, 0, [1.0, 0.0, 0.0])),
        (LAYOUT, layout(LAYOUT, "A-01", 1, PAPER_SPACE)),
        (EMPTY_SPACE, block(EMPTY_SPACE, "*Paper_Space0", 0, 0)),
        (EMPTY_LAYOUT, layout(EMPTY_LAYOUT, "Layout2", 2, EMPTY_SPACE)),
    ])
}

fn annotated_drawing() -> Vec<u8> {
    let path = [[0.0, 0.0], [30.0, 40.0], [60.0, 40.0]];
    let curve = path.map(|p| [p[0], p[1] + 100.0]);
    let mut objects = vec![
        (LAYER, layer(LAYER, "WALLS", 1, 0)),
        (DIMSTYLE, dim_style()),
        (MODEL_SPACE, block(MODEL_SPACE, "*Model_Space", LEADER, POLYLINE)),
        (LEADER, leader(LEADER, CURVED_LEADER, &path, false, true)),
        (CURVED_LEADER, leader(CURVED_LEADER, MLINE, &curve, true, false)),
        (MLINE, mline(TOLERANCE)),
        (TOLERANCE, tolerance(POLYLINE)),
    ];
    objects.extend(polyline_3d([(0, [200.0, 0.0]), (16, [900.0, 900.0]), (0, [210.0, 0.0]), (0, [210.0, 10.0])]));
    file(objects)
}

/// Linetypes at LTSCALE 1.5 (see `header`): dashes of 9 and gaps of 3.
fn dashed_drawing() -> Vec<u8> {
    file(vec![
        (LTYPE, ltype()),
        (LAYER, layer(LAYER, "AXES", 1, LTYPE)),
        (MODEL_SPACE, block(MODEL_SPACE, "*Model_Space", DASHED, RING)),
        (DASHED, line(DASHED, MODEL_SPACE, WIDE, [0.0, 0.0], [100.0, 0.0])),
        (WIDE, lwpolyline(WIDE, RING, &[[0.0, 50.0], [40.0, 50.0], [40.0, 70.0]], Ok(4.0))),
        // circle of radius 10, from 2 to 4 wide and back
        (RING, lwpolyline(RING, 0, &[[70.0, 60.0], [90.0, 60.0]], Err(&[(1.0, [2.0, 4.0]), (1.0, [4.0, 2.0])]))),
    ])
}

/// The whole file: section locators, objects, header variables, classes (none), object map (spec ch. 3, 9, 10, 23).
fn file(objects: Vec<(u64, Vec<u8>)>) -> Vec<u8> {
    let mut body = Vec::new();
    let mut map = Vec::new();
    let (mut last_handle, mut last_at) = (0, 0);
    for (handle, bytes) in objects {
        let at = 0x100 + body.len();
        // handle and offset deltas, as modular chars: 7 bits per byte, 6 in the last one (sign bit)
        let delta = at - last_at;
        map.extend([(handle - last_handle) as u8, delta as u8 | 0x80, (delta >> 7) as u8]);
        (last_handle, last_at) = (handle, at);
        body.extend(bytes);
    }

    let mut classes =
        vec![0x8D, 0xA1, 0xC4, 0xB8, 0xC4, 0xA9, 0xF8, 0xC5, 0xC0, 0xDC, 0xF4, 0x5F, 0xE7, 0xCF, 0xB6, 0x8A];
    classes.extend([0; 6]); // size 0, CRC

    let mut handles = ((map.len() + 2) as u16).to_be_bytes().to_vec();
    handles.extend(map);
    handles.extend([0, 0, 0, 2, 0, 0]); // CRC (not checked), then the empty last block

    let header = header(4);
    let header_at = 0x100 + body.len();
    let classes_at = header_at + header.len();
    let handles_at = classes_at + classes.len();
    let mut f = b"AC1015".to_vec();
    f.resize(0x15, 0);
    f.extend(3u32.to_le_bytes());
    for (n, at, size) in [(0, header_at, header.len()), (1, classes_at, classes.len()), (2, handles_at, handles.len())] {
        f.push(n);
        f.extend((at as u32).to_le_bytes());
        f.extend((size as u32).to_le_bytes());
    }
    let crc = crc8(0, &f) ^ 0xA598;
    f.extend(crc.to_le_bytes());
    f.extend([0x95, 0xA0, 0x4E, 0x28, 0x99, 0x82, 0x1A, 0xE5, 0x5E, 0x41, 0xE0, 0x5F, 0x9D, 0x3A, 0x4D, 0x00]);
    f.resize(0x100, 0);
    f.extend(body);
    f.extend(header);
    f.extend(classes);
    f.extend(handles);
    f
}

#[test]
fn reads_every_object() {
    let d = Drawing::load(&drawing(), 2).unwrap();
    assert!(d.errors.is_empty(), "{:?}", d.errors);
    assert_eq!(d.unit, "mm");
    assert_eq!(d.layers[&LAYER].name, "WALLS");
    assert_eq!(d.blocks[&MODEL_SPACE].entities, [LINE, CIRCLE, INSERT]);
    assert_eq!(d.blocks[&DOOR].entities, [DOOR_LINE]);
    assert!(d.blocks.values().all(|b| b.exact));
    assert!(d.entities.values().all(|e| e.exact && e.layer == LAYER));
    assert!(matches!(d.entities[&LINE].kind, Kind::Line { a: [0.0, 0.0], b: [100.0, 50.0] }));
    assert!(matches!(d.entities[&CIRCLE].kind, Kind::Circle { center: [40.0, 30.0], radius: 12.5, .. }));
    assert!(matches!(d.entities[&INSERT].kind, Kind::Insert { block: DOOR, insert: [200.0, 10.0], .. }));
}

#[test]
fn places_the_inserted_block() {
    let s = Scene::build(&Drawing::load(&drawing(), 1).unwrap(), MODEL_SPACE);
    let world = [s.bbox[0] + s.origin[0], s.bbox[1] + s.origin[1], s.bbox[2] + s.origin[0], s.bbox[3] + s.origin[1]];
    assert_eq!(world, [0.0, 0.0, 200.0, 50.0]); // the door line is at x = 200
    assert_eq!(s.blocks.len(), 2);
}

#[test]
fn snaps_to_the_points_of_the_drawing() {
    let s = Scene::build(&Drawing::load(&drawing(), 1).unwrap(), MODEL_SPACE);
    let picker = Picker::new(&s);
    let snap = |x: f64, y: f64| {
        let hit = picker.pick(&s, [x - s.origin[0], y - s.origin[1]], 0.5, &|_| true, &|_| false, false).1;
        hit.map(|h| (h.kind, [h.p[0] + s.origin[0], h.p[1] + s.origin[1]].map(|v| (v * 100.0).round() / 100.0)))
    };
    assert_eq!(snap(0.1, 0.1), Some((SnapKind::End, [0.0, 0.0])));
    assert_eq!(snap(50.1, 25.1), Some((SnapKind::Mid, [50.0, 25.0])));
    assert_eq!(snap(200.1, 18.9), Some((SnapKind::End, [200.0, 19.0])), "inside the block");
    assert_eq!(snap(40.1, 30.1), Some((SnapKind::Center, [40.0, 30.0])));
    assert_eq!(snap(52.4, 30.1), Some((SnapKind::Quadrant, [52.5, 30.0])));
    // y = x / 2 meets the circle at x = (110 + sqrt(381.25)) / 2.5
    assert_eq!(snap(51.7, 25.8), Some((SnapKind::Cross, [51.81, 25.9])));
    // the circle at 45 degrees: a joint between two chords, not a point of the drawing
    let q = 12.5 * std::f64::consts::FRAC_1_SQRT_2;
    assert_eq!(snap(40.0 + q, 30.0 + q), None);
}

#[test]
fn tells_the_block_and_the_attributes_of_an_element() {
    let mut d = Drawing::load(&drawing(), 1).unwrap();
    let attribute = 0x60;
    let mut e = d.entities[&LINE].clone();
    let text = Text {
        insert: [200.0, 40.0],
        align: [0.0; 2],
        height: 2.0,
        rotation: 0.0,
        width_factor: 1.0,
        oblique: 0.0,
        halign: 0,
        valign: 0,
        value: "D-07".into(),
        extrusion: [0.0, 0.0, 1.0],
        style: 0,
    };
    (e.handle, e.owner, e.kind) = (attribute, Some(INSERT), Kind::Attrib { text, tag: "CODE".into(), flags: 0, is_def: false });
    d.entities.insert(attribute, e);
    let Kind::Insert { block, attribs, .. } = &mut d.entities.get_mut(&INSERT).unwrap().kind else { panic!() };
    attribs.push(attribute);
    let name = d.blocks[block].name.clone();

    let s = Scene::build(&d, MODEL_SPACE);
    let picker = Picker::new(&s);
    let insert_at = |x: f64, y: f64| {
        let hit = picker.pick(&s, [x - s.origin[0], y - s.origin[1]], 0.5, &|_| true, &|_| false, true).0.unwrap();
        s.inst_inserts[hit.inst] as u64
    };
    assert_eq!((insert_at(200.0, 19.0), insert_at(20.0, 10.0)), (INSERT, 0));

    let last_two = |h, insert| {
        let v = entity_details(&d, h, insert).unwrap().values;
        format!("{:?}", &v[v.len() - 2..])
    };
    let expected = format!("[(\"Block\", Text({name:?})), (\"CODE\", Text(\"D-07\"))]");
    assert_eq!(last_two(DOOR_LINE, INSERT), expected);
    assert_eq!(last_two(attribute, 0), expected, "an attribute belongs to its INSERT");
    assert!(!last_two(LINE, 0).contains("Block"));
}

#[test]
fn a_frozen_insert_hides_nested_blocks() {
    let mut d = Drawing::load(&drawing(), 1).unwrap();
    let (frozen, wrap, nested) = (0x60, 0x61, 0x62);
    let mut layer = d.layers[&LAYER].clone();
    (layer.handle, layer.name, layer.flags) = (frozen, "X".into(), 1);
    d.layers.insert(frozen, layer);
    // model space -> insert on the frozen layer -> WRAP -> insert on WALLS -> DOOR
    let mut inner = d.entities[&INSERT].clone();
    if let Kind::Insert { insert, .. } = &mut inner.kind {
        *insert = [0.0, 0.0];
    }
    d.entities.insert(nested, inner);
    let mut block = d.blocks[&DOOR].clone();
    block.entities = vec![nested];
    d.blocks.insert(wrap, block);
    let outer = d.entities.get_mut(&INSERT).unwrap();
    outer.layer = frozen;
    if let Kind::Insert { block, .. } = &mut outer.kind {
        *block = wrap;
    }
    let s = Scene::build(&d, MODEL_SPACE);
    let picker = Picker::new(&s);
    let x = s.layer_handles.iter().position(|&h| h == frozen).unwrap() as u16;
    let door = |is_frozen: bool| {
        let p = [200.0 - s.origin[0], 19.0 - s.origin[1]];
        picker.pick(&s, p, 0.5, &|_| true, &|l| is_frozen && l == x, false).1.is_some()
    };
    assert!(door(false), "a layer that is only off keeps the content of its inserts");
    assert!(!door(true));
    // the export follows the same rule
    let paths = |frozen: bool| {
        let layers: Vec<_> = (0..s.layer_handles.len()).map(|l| Layer { on: l != x as usize, frozen: frozen && l == x as usize, color: None }).collect();
        let o = Options { format: Format::Svg, layers: &layers, texts: true, fills: true };
        let svg = export(&s, Tab::Model { scale: 1.0 }, &o).unwrap().data;
        String::from_utf8(svg).unwrap().matches("<path").count()
    };
    assert!(paths(true) < paths(false));
}

#[test]
fn places_the_model_on_the_sheet() {
    let d = Drawing::load(&drawing(), 1).unwrap();
    assert!(d.layouts.iter().all(|l| l.exact));
    let sheets = sheets(&d);
    assert_eq!(sheets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["A-01"], "the empty layout is left out");
    assert_eq!(sheets[0].block, PAPER_SPACE);
    assert_eq!(sheets[0].paper, Some([-10.0, -10.0, 410.0, 287.0]));
    let [plan, side] = &sheets[0].viewports[..] else { panic!("the sheet itself is not a view") };
    assert_eq!(plan.rect, [50.0, 50.0, 250.0, 150.0]);
    assert_eq!(plan.frozen_layers, [LAYER]);
    let m = plan.to_paper.unwrap();
    let at = |x: f64, y: f64| [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]].map(|v| (v * 1e6).round() / 1e6);
    assert_eq!(at(50.0, 20.0), [147.0, 96.0], "the target is 30, 40 away from the center of the view");
    assert_eq!(at(150.0, 20.0), [147.0, 106.0], "the x axis of the model goes up");
    assert_eq!(side.to_paper, None);

    let (model, page) = (Scene::build(&d, MODEL_SPACE), Scene::build(&d, PAPER_SPACE));
    assert!(page.blocks.is_empty(), "the views are not lines of the sheet");
    let w = Window::new(plan, model.origin, &model.layer_handles, page.origin);
    assert_eq!(w.hidden, [true], "WALLS is frozen in this view");
    let [x, y] = apply(&w.to_page.unwrap(), 50.0 - model.origin[0], 20.0 - model.origin[1]);
    assert_eq!([x + page.origin[0], y + page.origin[1]].map(|v| (v * 1e6).round() / 1e6), [147.0, 96.0]);
}

/// Every offset of the cross reference table must point at its object.
fn check_xref(pdf: &str) {
    let start: usize = pdf.rsplit("startxref\n").next().unwrap().lines().next().unwrap().parse().unwrap();
    let mut lines = pdf[start..].lines();
    assert_eq!(lines.next(), Some("xref"));
    let count: usize = lines.next().unwrap().strip_prefix("0 ").unwrap().parse().unwrap();
    for (i, entry) in lines.skip(1).take(count - 1).enumerate() {
        assert_eq!(entry.len(), 19, "20 bytes with the end of line");
        assert!(pdf[entry[..10].parse().unwrap()..].starts_with(&format!("{} 0 obj", i + 1)));
    }
    let stream = pdf.split_once("stream\n").unwrap().1.split_once("endstream").unwrap().0;
    assert!(pdf.contains(&format!("/Length {} ", stream.len())));
}

#[test]
fn exports_to_scale() {
    let d = Drawing::load(&drawing(), 1).unwrap();
    let model = Scene::build(&d, MODEL_SPACE);
    let run = |tab: Tab, format| {
        let o = Options { format, layers: &[], texts: true, fills: true };
        export(&model, tab, &o).map(|e| String::from_utf8(e.data).unwrap())
    };
    // 200 x 50 mm at 1:2 with 1 mm around; the 9 mm line of the block is 4.5 mm long
    let pdf = run(Tab::Model { scale: 2.0 }, Format::Pdf).unwrap();
    assert!(pdf.contains("/MediaBox [0 0 289.134 76.535] "), "102 x 27 mm");
    assert!(pdf.contains("286.299 17.008 m\n286.299 29.764 l\n"), "12.756 pt = 4.5 mm");
    check_xref(&pdf);
    let svg = run(Tab::Model { scale: 2.0 }, Format::Svg).unwrap();
    assert!(svg.contains(r#"width="102mm" height="27mm" viewBox="0 0 289.134 76.535""#));
    assert!(svg.contains("M286.299 59.528L286.299 46.772"));

    let large = run(Tab::Model { scale: 0.01 }, Format::Pdf).unwrap();
    assert!(large.contains("/UserUnit 4 "), "20 m is more than 14400 points");
    assert!(run(Tab::Model { scale: 1e-7 }, Format::Pdf).is_err());
    assert!(run(Tab::Model { scale: 0.0 }, Format::Svg).is_err());

    let (sheet, page) = (&sheets(&d)[0], Scene::build(&d, PAPER_SPACE));
    assert!(!sheet.inches);
    let pdf = run(Tab::Layout { sheet, scene: &page }, Format::Pdf).unwrap();
    assert!(pdf.contains("/MediaBox [0 0 1190.551 841.89] "), "A3 at 1:1");
    check_xref(&pdf);
}

#[test]
fn reads_annotations_and_3d_polylines() {
    let d = Drawing::load(&annotated_drawing(), 1).unwrap();
    assert!(d.errors.is_empty(), "{:?}", d.errors);
    assert_eq!(d.blocks[&MODEL_SPACE].entities, [LEADER, CURVED_LEADER, MLINE, TOLERANCE, POLYLINE]);
    let mut other: Vec<_> = d.entities.iter().filter(|(_, e)| !e.exact).map(|(&h, _)| h).collect();
    other.sort();
    assert_eq!(other, [VERTEX + 1, SEQEND], "only the control point and the end mark are not decoded");
    let Kind::MLine { closed: true, segs, .. } = &d.entities[&MLINE].kind else { panic!() };
    assert_eq!(segs.len(), 9);
    assert_eq!(segs[1..3], [[[101.0, 1.0], [104.0, 1.0]], [[106.0, 1.0], [109.0, 1.0]]], "cut on the first side");
    assert_eq!(segs[8], [[101.0, 9.0], [101.0, 1.0]], "back to the first vertex");
    let value = |h, name| {
        let v = entity_details(&d, h, 0).unwrap().values;
        format!("{:?}", v.iter().find(|v| v.0 == name).unwrap().1)
    };
    assert_eq!(value(LEADER, "Length"), "Len(80.0)");
    assert_eq!(value(CURVED_LEADER, "Path"), "Text(\"spline\")");
    assert_eq!(value(MLINE, "Length"), "Len(40.0)");
    assert_eq!(value(TOLERANCE, "Text"), "Text(\"position | 0.1 | A\")");
    assert_eq!(value(TOLERANCE, "Rotation"), "Ang(90.0)");
    assert_eq!(value(POLYLINE, "Area"), "Area(50.0)");
}

#[test]
fn draws_annotations_and_3d_polylines() {
    let s = Scene::build(&Drawing::load(&annotated_drawing(), 1).unwrap(), MODEL_SPACE);
    assert!(s.bbox[2] + s.origin[0] < 211.0, "the control point is not drawn");
    let of = |h: u64| s.ids.iter().filter(|&&id| id as u64 == h).count();
    assert_eq!([LEADER, MLINE, POLYLINE].map(of), [2, 9, 3]);
    assert!(of(CURVED_LEADER) > 2);
    // one arrowhead, of 2.5 x 2 along 3, 4
    let [cx, cy] = s.centers[0];
    let fill: Vec<_> = s.fill_positions.chunks(2).map(|p| [p[0] as f64 + cx, p[1] as f64 + cy]).collect();
    let [tip, a, b] = fill[..] else { panic!("{fill:?}") };
    let near = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-3;
    assert!(near(tip, [0.0, 0.0]) && near([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], [3.0, 4.0]), "{fill:?}");
    assert_eq!((s.texts.len(), s.texts[0].height), (1, 7.0));

    let picker = Picker::new(&s);
    let snap = |x: f64, y: f64| {
        let hit = picker.pick(&s, [x - s.origin[0], y - s.origin[1]], 0.5, &|_| true, &|_| false, false).1;
        hit.map(|h| (h.kind, [h.p[0] + s.origin[0], h.p[1] + s.origin[1]].map(|v| (v * 100.0).round() / 100.0)))
    };
    assert_eq!(snap(30.1, 40.1), Some((SnapKind::End, [30.0, 40.0])));
    assert_eq!(snap(60.1, 140.1), Some((SnapKind::End, [60.0, 140.0])), "end of the spline");
    assert_eq!(snap(104.1, 1.1), Some((SnapKind::End, [104.0, 1.0])));
    assert_eq!(snap(205.1, 5.1), Some((SnapKind::Mid, [205.0, 5.0])), "the side that closes the polyline");
}

#[test]
fn draws_dashes_and_widths() {
    let mut d = Drawing::load(&dashed_drawing(), 1).unwrap();
    assert!(d.errors.is_empty(), "{:?}", d.errors);
    assert_eq!((d.ltscale, &d.linetypes[&LTYPE][..]), (1.5, &[6.0, -2.0][..]));
    assert!(d.entities.values().all(|e| e.exact && e.linetype.is_none()));
    let Kind::LwPolyline { widths, .. } = &d.entities[&RING].kind else { panic!() };
    assert_eq!(widths[..], [[2.0, 4.0], [4.0, 2.0]]);
    d.entities.get_mut(&RING).unwrap().linetype = Some(0); // continuous

    let s = Scene::build(&d, MODEL_SPACE);
    let of = |h: u64| s.ids.iter().filter(|&&id| id as u64 == h).count();
    assert_eq!([DASHED, WIDE].map(of), [9, 7], "8 whole periods in 100; 6 dashes, one around the corner");
    assert!(s.blocks[0].fill_count == 0 && s.blocks[0].wide_count > 0, "no parity: crossings are not holes");
    // how many triangles cover a point
    let [cx, cy] = s.centers[0];
    let fill: Vec<_> = s.fill_positions.chunks(2).map(|p| [p[0] as f64 + cx, p[1] as f64 + cy]).collect();
    let covered = |p: [f64; 2]| {
        let left = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0;
        fill.chunks(3).filter(|t| left(t[0], t[1]) == left(t[1], t[2]) && left(t[1], t[2]) == left(t[2], t[0])).count()
    };
    assert_eq!([[2.0, 51.9], [2.0, 52.1], [6.0, 50.1], [12.0, 48.1]].map(covered), [1, 0, 0, 1]);
    assert_eq!([[80.1, 51.4], [80.1, 48.6], [80.1, 48.4], [80.1, 51.6]].map(covered), [1, 1, 0, 0], "3 wide there");
    for i in 0..360 {
        let (sin, cos) = (i as f64 + 0.37).to_radians().sin_cos();
        assert!([9.3, 10.0, 10.7].iter().all(|r| covered([80.0 + r * cos, 60.0 + r * sin]) > 0), "at {i} degrees");
    }

    let picker = Picker::new(&s);
    let pick = |x: f64, y: f64| {
        let find = |seg| picker.pick(&s, [x - s.origin[0], y - s.origin[1]], 0.5, &|_| true, &|_| false, seg);
        let snap = find(false).1.map(|h| (h.kind, [h.p[0] + s.origin[0], h.p[1] + s.origin[1]].map(|v| (v * 100.0).round() / 100.0)));
        (find(true).0.is_some(), snap)
    };
    assert_eq!(pick(0.1, 0.1).1, Some((SnapKind::End, [0.0, 0.0])));
    assert_eq!(pick(50.1, 0.1).1, Some((SnapKind::Mid, [50.0, 0.0])));
    assert_eq!(pick(40.1, 50.1).1, Some((SnapKind::End, [40.0, 50.0])));
    assert_eq!(pick(6.4, 0.1), (true, None), "the end of a dash is not a point of the drawing");
    assert_eq!(pick(14.0, 0.1), (true, None), "nor its middle");
    assert_eq!(pick(8.0, 0.1), (false, None), "a gap");
    let length = |h| format!("{:?}", entity_details(&d, h, 0).unwrap().values.iter().find(|v| v.0 == "Length").unwrap().1);
    assert_eq!([DASHED, WIDE].map(length), ["Len(100.0)", "Len(60.0)"]);

    // a scale that would give millions of dashes
    d.ltscale = 1e-6;
    let s = Scene::build(&d, MODEL_SPACE);
    assert_eq!(s.ids.iter().filter(|&&id| id as u64 == DASHED).count(), 1);
}

#[test]
fn truncated_file_is_an_error() {
    let f = drawing();
    for n in 0..f.len() {
        assert!(Drawing::load(&f[..n], 1).is_err(), "cut at {n}");
    }
}

#[test]
fn damaged_file_does_not_crash() {
    for f in [drawing(), annotated_drawing(), dashed_drawing()] {
        for i in 0..f.len() {
            let mut bad = f.clone();
            bad[i] ^= 0xFF;
            if let Ok(d) = Drawing::load(&bad, 1) {
                Scene::build(&d, MODEL_SPACE);
                sheets(&d);
                d.entities.keys().for_each(|&h| drop(entity_details(&d, h, 0)));
            }
        }
    }
}
