//! CadGlance web: load a .dwg file, build the scene in memory and serve a WebGL2 viewer on 127.0.0.1.
//! Nothing derived from the drawing is written to disk.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use cadglance::drawing::Drawing;
use cadglance::entities::P2;
use cadglance::export::{Exported, Format, Layer, Options, Tab, export};
use cadglance::geom::Scene;
use cadglance::info::entity_info;
use cadglance::sheet::{Sheet, Window, sheets};
use cadglance::text::json_str;

const INDEX: &str = include_str!("../../web/index.html");
const ICON: &str = include_str!("../../assets/cadglance.svg");

struct Viewer {
    drawing: Drawing,
    model: Payload,
    model_origin: P2,
    model_block: u64,
    layer_handles: Vec<u64>,
    /// The layouts, each with its data from the first time it is asked for.
    sheets: Vec<(Sheet, OnceLock<Payload>)>,
}

impl Viewer {
    /// Page 0 is the model, then the layouts.
    fn page(&self, i: usize) -> Option<&Payload> {
        let Some(i) = i.checked_sub(1) else { return Some(&self.model) };
        let (sheet, data) = self.sheets.get(i)?;
        Some(data.get_or_init(|| {
            let scene = Scene::build(&self.drawing, sheet.block);
            Payload::new(&scene, &sheet_json(sheet, scene.origin, self.model_origin, &self.layer_handles))
        }))
    }
}

/// The paper and the views, relative to the origins of the scenes, as JSON members.
fn sheet_json(s: &Sheet, origin: P2, model_origin: P2, layers: &[u64]) -> String {
    let [x, y] = origin;
    let paper = s.paper.map_or("null".into(), |r| format!("{:?}", [r[0] - x, r[1] - y, r[2] - x, r[3] - y]));
    let views = s.viewports.iter().map(|v| {
        let w = Window::new(v, model_origin, layers, origin);
        let hidden: Vec<usize> = (0..w.hidden.len()).filter(|&l| w.hidden[l]).collect();
        let to_page = w.to_page.map_or("null".into(), |m| format!("{m:?}"));
        format!("{{\"rect\":{:?},\"toPage\":{to_page},\"hidden\":{hidden:?}}}", w.rect)
    });
    format!("\"paper\":{paper},\"windows\":[{}]", views.collect::<Vec<_>>().join(","))
}

struct Payload {
    meta: Vec<u8>,
    positions: Vec<u8>,
    colors: Vec<u8>,
    ids: Vec<u8>,
    fill_positions: Vec<u8>,
    fill_colors: Vec<u8>,
    instances: Vec<u8>,
    inst_colors: Vec<u8>,
    layers: Vec<u8>,
    fill_layers: Vec<u8>,
    inst_layers: Vec<u8>,
    inst_inserts: Vec<u8>,
    curved: Vec<u8>,
    snap_positions: Vec<u8>,
    snap_kinds: Vec<u8>,
    snap_layers: Vec<u8>,
}

impl Payload {
    /// `extra` are JSON members to add to the scene's own.
    fn new(scene: &Scene, extra: &str) -> Payload {
        Payload {
            // meta_json() is an object: put the extra members in front of its first field.
            meta: format!("{{{extra},{}", &scene.meta_json()[1..]).into_bytes(),
            positions: f32_bytes(&scene.positions),
            colors: scene.colors.clone(),
            ids: scene.ids.iter().flat_map(|x| x.to_le_bytes()).collect(),
            fill_positions: f32_bytes(&scene.fill_positions),
            fill_colors: scene.fill_colors.clone(),
            instances: f32_bytes(&scene.instances),
            inst_colors: scene.inst_colors.clone(),
            layers: u16_bytes(&scene.layers),
            fill_layers: u16_bytes(&scene.fill_layers),
            inst_layers: u16_bytes(&scene.inst_layers),
            inst_inserts: scene.inst_inserts.iter().flat_map(|x| x.to_le_bytes()).collect(),
            curved: scene.curved.clone(),
            snap_positions: f32_bytes(&scene.snap_positions),
            snap_kinds: scene.snap_kinds.iter().map(|k| *k as u8).collect(),
            snap_layers: u16_bytes(&scene.snap_layers),
        }
    }

    fn files(&self) -> [(&'static str, &[u8]); 16] {
        [
            ("meta.json", &self.meta),
            ("positions.bin", &self.positions),
            ("colors.bin", &self.colors),
            ("ids.bin", &self.ids),
            ("fillpos.bin", &self.fill_positions),
            ("fillcol.bin", &self.fill_colors),
            ("instances.bin", &self.instances),
            ("instcol.bin", &self.inst_colors),
            ("layers.bin", &self.layers),
            ("filllayers.bin", &self.fill_layers),
            ("instlayers.bin", &self.inst_layers),
            ("instinserts.bin", &self.inst_inserts),
            ("curved.bin", &self.curved),
            ("snappos.bin", &self.snap_positions),
            ("snapkinds.bin", &self.snap_kinds),
            ("snaplayers.bin", &self.snap_layers),
        ]
    }

    fn file(&self, name: &str) -> Option<(&'static str, &[u8])> {
        let body = self.files().into_iter().find(|(n, _)| *n == name)?.1;
        Some((if name.ends_with(".json") { "application/json; charset=utf-8" } else { "application/octet-stream" }, body))
    }

    fn len(&self) -> usize {
        self.files().iter().map(|(_, b)| b.len()).sum()
    }
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| {
        eprintln!("usage: cadglance-web <file.dwg> [port]");
        std::process::exit(2);
    });
    let port: u16 = args.next().map_or(8080, |p| p.parse().expect("port must be a number"));

    let t0 = Instant::now();
    let raw = std::fs::read(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1);
    });
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let d = Drawing::load(&raw, threads).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1);
    });
    drop(raw);
    // Identifies the drawing in the settings the viewer keeps per file.
    let file = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone().into());
    let t_load = t0.elapsed();
    let Some(ms) = d.blocks.values().find(|b| b.name.eq_ignore_ascii_case("*Model_Space")).map(|b| b.handle) else {
        eprintln!("{path}: no *Model_Space block");
        std::process::exit(1);
    };
    let t1 = Instant::now();
    let scene = Scene::build(&d, ms);
    let t_scene = t1.elapsed();
    println!(
        "loaded in {t_load:?}, scene in {t_scene:?}: {} batches, {} line vertices, {} fill vertices, {} instances, {} texts, {} segments and {} triangles drawn",
        scene.blocks.len(),
        scene.positions.len() / 2,
        scene.fill_positions.len() / 2,
        scene.instances.len() / 6,
        scene.texts.len(),
        scene.segments_drawn,
        scene.triangles_drawn
    );
    let sheets: Vec<_> = sheets(&d).into_iter().map(|s| (s, OnceLock::new())).collect();
    let names: Vec<String> = std::iter::once("Model").chain(sheets.iter().map(|(s, _)| s.name.as_str())).map(json_str).collect();
    let extra = format!("\"file\":{},\"pages\":[{}]", json_str(&file.to_string_lossy()), names.join(","));
    let viewer = Arc::new(Viewer {
        model: Payload::new(&scene, &extra),
        model_origin: scene.origin,
        model_block: ms,
        layer_handles: scene.layer_handles.clone(),
        sheets,
        drawing: d,
    });
    drop(scene);
    println!("payload {:.1} MB (meta {:.1} MB)", viewer.model.len() as f64 / 1e6, viewer.model.meta.len() as f64 / 1e6);

    // Loopback only: the drawing is confidential.
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|e| {
        eprintln!("cannot listen on 127.0.0.1:{port}: {e}");
        std::process::exit(1);
    });
    println!("viewer: http://127.0.0.1:{port}/");
    for stream in listener.incoming().flatten() {
        let v = Arc::clone(&viewer);
        std::thread::spawn(move || {
            if let Err(e) = serve(stream, &v) {
                eprintln!("request failed: {e}");
            }
        });
    }
}

/// What "/export?..." asks for.
#[derive(Debug, PartialEq)]
struct ExportQuery {
    page: usize,
    format: Format,
    scale: f64,
    texts: bool,
    fills: bool,
    layers: Vec<Layer>,
}

/// "page=0&format=pdf&scale=100&texts=1&fills=1&layers=1.0.2.1ff0000": all required; one item
/// per layer: 0 off, 1 shown, 2 frozen, then the colour of the user if any. None: not a valid request.
fn parse_export(query: &str, layer_count: usize) -> Option<ExportQuery> {
    let mut params = query.split('&').map(|p| p.split_once('='));
    let mut next = |name: &str| params.next()?.filter(|p| p.0 == name).map(|p| p.1);
    let flag = |v: &str| match v {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    };
    let page = next("page")?.parse().ok()?;
    let format = match next("format")? {
        "pdf" => Format::Pdf,
        "svg" => Format::Svg,
        _ => return None,
    };
    let scale = next("scale")?.parse().ok().filter(|s: &f64| s.is_finite() && *s > 0.0)?;
    let (texts, fills) = (flag(next("texts")?)?, flag(next("fills")?)?);
    let list = next("layers")?;
    let layers: Vec<_> = list
        .split('.')
        .filter(|_| !list.is_empty())
        .map(|item| {
            let (on, frozen) = match item.get(..1)? {
                "0" => (false, false),
                "1" => (true, false),
                "2" => (false, true),
                _ => return None,
            };
            let hex = &item[1..];
            let color = match hex.len() {
                0 => None,
                6 if hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
                    let [_, r, g, b] = u32::from_str_radix(hex, 16).ok()?.to_be_bytes();
                    Some([r, g, b])
                }
                _ => return None,
            };
            Some(Layer { on, frozen, color })
        })
        .collect::<Option<_>>()?;
    (params.next().is_none() && layers.len() == layer_count).then_some(ExportQuery { page, format, scale, texts, fills, layers })
}

/// The file of an export. Err: status line and message for the user.
/// shortcut: the scenes are built again for every export; keep them if that gets slow.
fn export_file(v: &Viewer, query: &str) -> Result<(Format, Exported), (&'static str, String)> {
    let bad = || ("400 Bad Request", "invalid export request".to_string());
    let q = parse_export(query, v.layer_handles.len()).ok_or_else(bad)?;
    let sheet = match q.page.checked_sub(1) {
        Some(i) => Some(&v.sheets.get(i).ok_or_else(bad)?.0),
        None => None,
    };
    let model = Scene::build(&v.drawing, v.model_block);
    let page = sheet.map(|s| Scene::build(&v.drawing, s.block));
    let tab = match (sheet, &page) {
        (Some(sheet), Some(scene)) => Tab::Layout { sheet, scene },
        _ => Tab::Model { scale: q.scale },
    };
    let o = Options { format: q.format, layers: &q.layers, texts: q.texts, fills: q.fills };
    export(&model, tab, &o).map(|e| (q.format, e)).map_err(|e| ("422 Unprocessable Content", e))
}

/// True if a Host header value names this machine, with or without a port.
fn is_local_host(host: &str) -> bool {
    let name = match host.split_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => name,
        Some(_) => return false,
        None => host,
    };
    name == "127.0.0.1" || name.eq_ignore_ascii_case("localhost")
}

/// One file of a page: "<page>/<file>".
fn page_file<'a>(v: &'a Viewer, path: &str) -> Option<(&'static str, &'a [u8])> {
    let (page, file) = path.split_once('/')?;
    v.page(page.parse().ok()?)?.file(file)
}

fn serve(mut s: TcpStream, v: &Viewer) -> std::io::Result<()> {
    let mut line = String::new();
    let mut r = BufReader::new(s.try_clone()?);
    r.read_line(&mut line)?;
    // drain headers, checking Host
    let mut h = String::new();
    let mut local = false;
    while r.read_line(&mut h)? > 2 {
        if let Some((name, value)) = h.split_once(':')
            && name.eq_ignore_ascii_case("host")
        {
            local = is_local_host(value.trim());
        }
        h.clear();
    }
    let target = line.split_whitespace().nth(1).unwrap_or("/");
    let info;
    let exported;
    // headers of a download
    let mut extra = String::new();
    let (status, ctype, body): (&str, &str, &[u8]) = match target {
        // A DNS rebinding page reaches this server under its own host name.
        _ if !local => ("403 Forbidden", "text/plain", b"forbidden host"),
        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", INDEX.as_bytes()),
        "/icon.svg" => ("200 OK", "image/svg+xml", ICON.as_bytes()),
        t if t.starts_with("/page/") => match page_file(v, &t["/page/".len()..]) {
            Some((ctype, body)) => ("200 OK", ctype, body),
            None => ("404 Not Found", "text/plain", b"not found"),
        },
        t if t.starts_with("/export?") => {
            exported = export_file(v, &t["/export?".len()..]);
            match &exported {
                Ok((format, e)) => {
                    let ctype = match format {
                        Format::Pdf => "application/pdf",
                        Format::Svg => "image/svg+xml",
                    };
                    extra = format!("Content-Disposition: attachment\r\nX-Unprintable: {}\r\n", e.unprintable);
                    ("200 OK", ctype, &e.data)
                }
                Err((status, message)) => (status, "text/plain; charset=utf-8", message.as_bytes()),
            }
        }
        t if t.starts_with("/entity?h=") => {
            info = t["/entity?h=".len()..].split_once("&insert=").and_then(|(h, insert)| {
                let hex = |s| u64::from_str_radix(s, 16).ok();
                entity_info(&v.drawing, hex(h)?, hex(insert)?)
            });
            match &info {
                Some(j) => ("200 OK", "application/json; charset=utf-8", j.as_bytes()),
                None => ("404 Not Found", "text/plain", b"entity not found"),
            }
        }
        _ => ("404 Not Found", "text/plain", b"not found"),
    };
    write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{extra}\r\n",
        body.len()
    )?;
    s.write_all(body)?;
    s.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_query() {
        let q = parse_export("page=1&format=svg&scale=50&texts=1&fills=0&layers=1.0ff8000.2", 3).unwrap();
        assert_eq!((q.page, q.format, q.scale, q.texts, q.fills), (1, Format::Svg, 50.0, true, false));
        let layer = |on, frozen, color| Layer { on, frozen, color };
        assert_eq!(q.layers, [layer(true, false, None), layer(false, false, Some([255, 128, 0])), layer(false, true, None)]);
        assert!(parse_export("page=0&format=pdf&scale=1&texts=1&fills=1&layers=", 0).is_some());
        for bad in [
            "page=0&format=png&scale=1&texts=1&fills=1&layers=1",
            "page=0&format=pdf&scale=0&texts=1&fills=1&layers=1",
            "page=0&format=pdf&scale=inf&texts=1&fills=1&layers=1",
            "page=-1&format=pdf&scale=1&texts=1&fills=1&layers=1",
            "page=0&format=pdf&scale=1&texts=1&fills=1&layers=1.1",
            "page=0&format=pdf&scale=1&texts=1&fills=1&layers=1+12345",
            "page=0&format=pdf&scale=1&texts=1&fills=1&layers=é",
            "page=0&format=pdf&scale=1&texts=1&fills=1&layers=1&x=1",
            "",
        ] {
            assert_eq!(parse_export(bad, 1), None, "{bad}");
        }
    }

    #[test]
    fn host_check() {
        for h in ["127.0.0.1", "127.0.0.1:8080", "localhost", "LOCALHOST:80"] {
            assert!(is_local_host(h), "{h}");
        }
        for h in ["evil.com", "127.0.0.1.evil.com", "localhost:8080.evil.com", "localhost:", ""] {
            assert!(!is_local_host(h), "{h}");
        }
    }
}
