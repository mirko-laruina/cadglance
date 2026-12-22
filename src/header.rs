//! AcDb:Header, the header variables (ODA spec ch. 9). Only INSUNITS, the unit of the drawing, and LTSCALE are kept.

use crate::bits::Bits;
use crate::container::{Error, Result, Version, err};
use crate::entities::cmc;
use crate::objects::tv;

const SENTINEL: [u8; 16] =
    [0xCF, 0x7B, 0x1F, 0x23, 0xFD, 0xDE, 0x38, 0xA9, 0x5F, 0x7C, 0x68, 0xB8, 0x4E, 0x6D, 0x33, 0x5F];

/// Symbol of the unit declared by the file, "" when it declares none. `ltscale`, the scale of all
/// linetypes, comes long before it and is set also when the unit is not readable.
pub fn parse_unit(data: &[u8], ver: Version, maint_version: u8, ltscale: &mut f64) -> Result<&'static str> {
    if data.get(..16) != Some(&SENTINEL[..]) {
        return err("header: bad sentinel");
    }
    let r = &mut Bits::new(data);
    r.skip_bytes(20)?; // sentinel, size
    if ver >= Version::R2018 || ver >= Version::R2010 && maint_version > 3 {
        r.rl()?; // size, high part
    }
    if ver >= Version::R2007 {
        r.rl()?; // size in bits
    }
    if ver >= Version::R2013 {
        r.bll()?; // REQUIREDVERSIONS
    }
    use Version::{R2000, R2004, R2007, R2010};
    let from = |v: Version, fields: &'static str| if ver >= v { fields } else { "" };
    let r2000 = |fields: &'static str| if ver < R2004 { fields } else { "" };
    let space = "d9 R4 d10 h2 s h d18"; // INSBASE to UCSORGBACK, for paper space and then for model space
    let old = ver < R2000;
    for fields in [
        "d4 t4 l2",
        if old { "s" } else { "" },
        r2000("h"),
        if old { "b15" } else { "b9" }, // DIMASO; R13-R14 have 6 more flags up to PELLIPSE
        from(R2004, "b"),
        if old { "b11 s12" } else { "b11 s8" }, // USRTIMER, PROXYGRAPHICS
        from(R2004, "l3"),
        "s19", // USERI1
    ] {
        skip(r, fields, ver)?;
    }
    let scale = r.bd()?;
    if scale.is_finite() && scale > 0.0 {
        *ltscale = scale;
    }
    if old {
        return Ok(""); // no INSUNITS
    }
    for fields in [
        "d20 t l4", // TEXTSIZE, MENUNAME, TDCREATE
        from(R2004, "l3"),
        "l4 c", // TDINDWG, CECOLOR
    ] {
        skip(r, fields, ver)?;
    }
    r.h()?; // HANDSEED, never in the handle stream
    for fields in [
        "h5 d", // CLAYER, PSVPSCALE
        space,
        space,
        "t2 d9", // DIMPOST, DIMSCALE
        from(R2007, "d2 s c"),
        "b6 s3", // DIMTOL
        from(R2007, "s"),
        "d9 b s b4 c3 s11 b2 s4 b s", // DIMTXT, DIMALT, DIMCLRD, DIMADEC
        from(R2007, "b"),
        from(R2010, "b d t d t"),
        "h5 s2 h9", // DIMTXSTY, DIMLWD, control objects
        r2000("h"),
        "h3 s2 t2 h3", // dictionaries, TSTACKALIGN, HYPERLINKBASE
        from(R2004, "h2"),
        "l", // flags
    ] {
        skip(r, fields, ver)?;
    }
    let unit = r.bs()?;
    let cepsntype = r.bs()?;
    if !(0..=3).contains(&cepsntype) {
        return err("header: variables out of step");
    }
    symbol(unit).ok_or_else(|| Error(format!("header: unit {unit}")))
}

/// Skips fields written as type and count: b B, s BS, l BL, d BD, R RD, c CMC, t TV, h H.
/// From R2007 on strings and handles are in streams of their own.
fn skip(r: &mut Bits, fields: &str, ver: Version) -> Result<()> {
    for f in fields.split_whitespace() {
        let (kind, n) = f.split_at(1);
        for _ in 0..n.parse().unwrap_or(1) {
            match kind {
                "b" => drop(r.b()?),
                "s" => drop(r.bs()?),
                "l" => drop(r.bl()?),
                "d" => drop(r.bd()?),
                "R" => drop(r.rd()?),
                "c" => cmc(r, None, ver)?,
                "t" => drop(tv(r, None, ver)?),
                _ if ver < Version::R2007 => drop(r.h()?),
                _ => {}
            }
        }
    }
    Ok(())
}

fn symbol(insunits: i16) -> Option<&'static str> {
    const SYMBOLS: [&str; 25] = [
        "", "in", "ft", "mi", "mm", "cm", "m", "km", "µin", "mil", "yd", "Å", "nm", "µm", "dm", "dam", "hm", "Gm", "au", "ly",
        "pc", "US ft", "US in", "US yd", "US mi",
    ];
    SYMBOLS.get(usize::try_from(insunits).ok()?).copied()
}
