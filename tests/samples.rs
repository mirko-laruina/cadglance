//! Classes of one sample file per version. Samples live outside the repo, in
//! `../samples/acadsharp` (or `CADGLANCE_SAMPLES`); the test is skipped when the folder is missing.

use std::path::PathBuf;

use cadglance::classes::parse_classes;
use cadglance::container::Container;
use cadglance::drawing::Drawing;
use cadglance::geom::Scene;

#[test]
fn classes_of_every_version() {
    let dir = std::env::var_os("CADGLANCE_SAMPLES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../samples/acadsharp"));
    if !dir.is_dir() {
        eprintln!("skipped: no samples in {}", dir.display());
        return;
    }
    for magic in ["AC1014", "AC1015", "AC1018", "AC1021", "AC1024", "AC1027", "AC1032"] {
        let path = dir.join(format!("sample_{magic}.dwg"));
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let c = Container::parse(&raw).unwrap_or_else(|e| panic!("{magic}: {e:?}"));
        let data = c.section("AcDb:Classes", 1).unwrap_or_else(|e| panic!("{magic}: {e:?}"));
        let classes = parse_classes(&data, c.ver).unwrap_or_else(|e| panic!("{magic}: {e:?}"));
        assert!(!classes.is_empty(), "{magic}: no classes");
        assert!(classes.iter().all(|k| k.number >= 500 && !k.dxf_name.is_empty()), "{magic}: bad class");
    }
}

/// Decoded entities, parse errors, texts and drawn segments of each sample. The values are today's
/// output, not a verified truth: update them when a decoder change is intended.
#[test]
fn scene_of_every_sample() {
    const EXPECTED: &[(&str, [u64; 4])] = &[
        ("AC1014", [413, 2, 106, 2215]),
        ("AC1015", [413, 2, 106, 2215]),
        ("AC1018", [412, 3, 106, 2197]),
        ("AC1021", [412, 3, 106, 2197]),
        ("AC1024", [412, 3, 106, 2197]),
        ("AC1027", [412, 3, 106, 2197]),
        ("AC1032", [412, 3, 105, 2197]),
    ];
    let root = std::env::var_os("CADGLANCE_SAMPLES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../samples/acadsharp"));
    if !root.is_dir() {
        eprintln!("skipped: no samples in {}", root.display());
        return;
    }
    let mut wrong = Vec::new();
    for (magic, want) in EXPECTED {
        let path = root.join(format!("sample_{magic}.dwg"));
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let d = Drawing::load(&raw, 2).unwrap_or_else(|e| panic!("{magic}: {e}"));
        let ms = d.blocks.values().find(|b| b.name.eq_ignore_ascii_case("*Model_Space")).expect("no model space").handle;
        let s = Scene::build(&d, ms);
        let got = [d.entities.len() as u64, d.errors.len() as u64, s.texts.len() as u64, s.segments_drawn];
        if got != *want {
            wrong.push(format!("(\"{magic}\", {got:?}),"));
        }
    }
    assert!(wrong.is_empty(), "different from expected:\n{}", wrong.join("\n"));
}
