//! NetCDF access layer. A `Dataset` is one or more files; when several files
//! are given, variables whose first dimension is the record (unlimited)
//! dimension are concatenated along it, as ncview does.

use std::{collections::HashMap, fmt::Write, path::PathBuf};

use anyhow::{Context, Result, bail};
use netcdf::{AttributeValue, Extent, Variable, types::NcVariableType};

use crate::calendar::TimeAxis;

#[derive(Clone, Debug)]
pub struct DimInfo {
    pub name: String,
    pub len: usize,
    pub coord: Option<Vec<f64>>,
    pub units: Option<String>,
    pub time: Option<TimeAxis>,
}

impl DimInfo {
    pub fn label(&self, i: usize) -> String {
        match (&self.coord, &self.time) {
            (Some(c), Some(t)) if i < c.len() => t.format(c[i]),
            (Some(c), None) if i < c.len() => format!("{} {}", fmt_num(c[i]), self.units.as_deref().unwrap_or("")),
            _ => format!("{i}"),
        }
    }

    pub fn value(&self, i: usize) -> f64 {
        self.coord.as_ref().and_then(|c| c.get(i).copied()).unwrap_or(i as f64)
    }
}

#[derive(Clone, Debug)]
pub struct VarInfo {
    pub path: String,
    pub long_name: Option<String>,
    pub units: Option<String>,
    pub dims: Vec<DimInfo>,
    concat: bool,
    missing: Vec<f64>,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
    scale: f64,
    offset: f64,
}

impl VarInfo {
    pub fn title(&self) -> String {
        let mut s = self.long_name.clone().unwrap_or_else(|| self.path.clone());
        if let Some(u) = &self.units {
            let _ = write!(s, " ({u})");
        }
        s
    }

    fn unpack(&self, raw: &mut [f64]) -> Vec<f32> {
        raw.iter()
            .map(|&v| {
                let bad = v.is_nan()
                    || self
                        .missing
                        .iter()
                        .any(|&m| v == m || (m.abs() > 1e30 && (v - m).abs() <= m.abs() * 1e-6))
                    || self.valid_min.is_some_and(|lo| v < lo)
                    || self.valid_max.is_some_and(|hi| v > hi);
                if bad {
                    f32::NAN
                } else {
                    (v * self.scale + self.offset) as f32
                }
            })
            .collect()
    }
}

/// A 2D field ready for display: `data[j * nx + i]`, NaN = missing.
pub struct Slice {
    pub nx: usize,
    pub ny: usize,
    pub data: Vec<f32>,
}

impl Slice {
    pub fn range(&self) -> Option<(f64, f64)> {
        finite_range(&self.data)
    }
}

pub fn finite_range(data: &[f32]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in data.iter().filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo <= hi).then_some((lo as f64, hi as f64))
}

pub struct Dataset {
    files: Vec<netcdf::File>,
    pub paths: Vec<PathBuf>,
    /// Start index of each file along the record dimension.
    rec_offsets: Vec<usize>,
    pub vars: Vec<VarInfo>,
    pub header: String,
}

impl Dataset {
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            bail!("no input files");
        }
        let files = paths
            .iter()
            .map(|p| netcdf::open(p).with_context(|| format!("opening {}", p.display())))
            .collect::<Result<Vec<_>>>()?;
        let first = &files[0];
        let rec_dim = first.dimensions().find(|d| d.is_unlimited()).map(|d| d.name());

        let mut rec_offsets = vec![0];
        if let Some(rd) = &rec_dim {
            for f in &files {
                let len = f.dimension_len(rd).unwrap_or(0);
                rec_offsets.push(rec_offsets.last().unwrap() + len);
            }
        }

        let mut ds = Self {
            files,
            paths: paths.to_vec(),
            rec_offsets,
            vars: vec![],
            header: String::new(),
        };
        let mut coord_cache: HashMap<String, DimInfo> = HashMap::new();
        let mut var_paths = vec![];
        collect_var_paths(ds.files[0].root().as_ref(), "", &mut var_paths);

        for path in var_paths {
            let Some(var) = ds.files[0].variable(&path) else {
                continue;
            };
            if !is_numeric(&var.vartype()) || var.dimensions().is_empty() {
                continue;
            }
            let concat = ds.files.len() > 1 && rec_dim.as_deref().is_some_and(|rd| var.dimensions()[0].name() == rd);
            let group = path.rsplit_once('/').map(|(g, _)| g);
            let mut dims = vec![];
            for (k, d) in var.dimensions().iter().enumerate() {
                let key = format!("{}/{}", group.unwrap_or(""), d.name());
                if !coord_cache.contains_key(&key) {
                    let info = ds.dim_info(&d.name(), d.len(), group, concat && k == 0);
                    coord_cache.insert(key.clone(), info);
                }
                let mut info = coord_cache[&key].clone();
                if concat && k == 0 {
                    info.len = *ds.rec_offsets.last().unwrap();
                }
                dims.push(info);
            }
            ds.vars.push(var_info(&var, path, dims, concat));
        }
        ds.header = header_text(&ds.files[0], &ds.paths);
        Ok(ds)
    }

    fn dim_info(&self, name: &str, len: usize, group: Option<&str>, concat: bool) -> DimInfo {
        let candidates = group
            .map(|g| format!("{g}/{name}"))
            .into_iter()
            .chain([name.to_string()]);
        for cand in candidates {
            let Some(v) = self.files[0].variable(&cand) else {
                continue;
            };
            if v.dimensions().len() != 1 || !is_numeric(&v.vartype()) {
                continue;
            }
            let read = |f: &netcdf::File| f.variable(&cand).and_then(|v| v.get_values::<f64, _>(..).ok());
            let coord: Option<Vec<f64>> = if concat {
                self.files
                    .iter()
                    .map(read)
                    .collect::<Option<Vec<_>>>()
                    .map(|v| v.concat())
            } else {
                read(&self.files[0])
            };
            let units = attr_string(&v, "units");
            let time = units
                .as_deref()
                .and_then(|u| TimeAxis::parse(u, attr_string(&v, "calendar").as_deref()));
            return DimInfo {
                name: name.into(),
                len,
                coord,
                units,
                time,
            };
        }
        DimInfo {
            name: name.into(),
            len,
            coord: None,
            units: None,
            time: None,
        }
    }

    /// Read a hyperslab; `count[k] == 1` for fixed dims. Concatenated
    /// variables are split across files along dimension 0.
    fn read(&self, vi: &VarInfo, start: &[usize], count: &[usize]) -> Result<Vec<f32>> {
        let mut raw: Vec<f64> = Vec::with_capacity(count.iter().product());
        if !vi.concat {
            raw = read_raw(&self.files[0], &vi.path, start, count)?;
        } else {
            let (s0, e0) = (start[0], start[0] + count[0]);
            for (fi, f) in self.files.iter().enumerate() {
                let (fs, fe) = (self.rec_offsets[fi], self.rec_offsets[fi + 1]);
                let (lo, hi) = (s0.max(fs), e0.min(fe));
                if lo >= hi {
                    continue;
                }
                let mut st = start.to_vec();
                let mut ct = count.to_vec();
                st[0] = lo - fs;
                ct[0] = hi - lo;
                raw.extend(read_raw(f, &vi.path, &st, &ct)?);
            }
        }
        Ok(vi.unpack(&mut raw))
    }

    /// 2D slice with `x`/`y` spanning full dims and other dims fixed at `idx`.
    pub fn slice(&self, var: usize, x: usize, y: usize, idx: &[usize]) -> Result<Slice> {
        let vi = &self.vars[var];
        let (mut start, mut count) = (idx.to_vec(), vec![1; idx.len()]);
        for &d in &[x, y] {
            start[d] = 0;
            count[d] = vi.dims[d].len;
        }
        let (nx, ny) = (vi.dims[x].len, vi.dims[y].len);
        let mut data = self.read(vi, &start, &count)?;
        if x < y {
            // Stored as [x][y]; transpose to [y][x].
            let src = std::mem::take(&mut data);
            data = (0..ny * nx).map(|k| src[(k % nx) * ny + k / nx]).collect();
        }
        Ok(Slice { nx, ny, data })
    }

    /// 1D profile along `dim` with other dims fixed at `idx`.
    pub fn series(&self, var: usize, dim: usize, idx: &[usize]) -> Result<Vec<f32>> {
        let vi = &self.vars[var];
        let (mut start, mut count) = (idx.to_vec(), vec![1; idx.len()]);
        start[dim] = 0;
        count[dim] = vi.dims[dim].len;
        self.read(vi, &start, &count)
    }

    /// Approximate data range from up to `max_frames` evenly spaced 2D frames.
    pub fn scan_range(&self, var: usize, x: usize, y: usize, max_frames: usize) -> Result<Option<(f64, f64)>> {
        let vi = &self.vars[var];
        let other: Vec<usize> = (0..vi.dims.len()).filter(|&d| d != x && d != y).collect();
        let total: usize = other.iter().map(|&d| vi.dims[d].len).product();
        let n = total.clamp(1, max_frames.max(1));
        let mut acc: Option<(f64, f64)> = None;
        for k in 0..n {
            let mut flat = if n > 1 { k * (total - 1) / (n - 1) } else { 0 };
            let mut idx = vec![0; vi.dims.len()];
            for &d in other.iter().rev() {
                idx[d] = flat % vi.dims[d].len;
                flat /= vi.dims[d].len;
            }
            if let Some((lo, hi)) = self.slice(var, x, y, &idx)?.range() {
                acc = Some(acc.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            }
        }
        Ok(acc)
    }
}

fn read_raw(f: &netcdf::File, path: &str, start: &[usize], count: &[usize]) -> Result<Vec<f64>> {
    let v = f
        .variable(path)
        .with_context(|| format!("variable {path} missing in {:?}", f.path()))?;
    let ext: Vec<Extent> = start.iter().zip(count).map(|(&s, &c)| (s..s + c).into()).collect();
    Ok(v.get_values::<f64, _>(ext)?)
}

fn collect_var_paths(group: Option<&netcdf::Group>, prefix: &str, out: &mut Vec<String>) {
    let Some(g) = group else { return };
    out.extend(g.variables().map(|v| format!("{prefix}{}", v.name())));
    for sub in g.groups() {
        collect_var_paths(Some(&sub), &format!("{prefix}{}/", sub.name()), out);
    }
}

fn is_numeric(t: &NcVariableType) -> bool {
    matches!(t, NcVariableType::Int(_) | NcVariableType::Float(_))
}

fn default_fill(t: &NcVariableType) -> f64 {
    use netcdf::types::{FloatType, IntType};
    match t {
        NcVariableType::Int(IntType::I8) => -127.0,
        NcVariableType::Int(IntType::U8) => 255.0,
        NcVariableType::Int(IntType::I16) => -32767.0,
        NcVariableType::Int(IntType::U16) => 65535.0,
        NcVariableType::Int(IntType::I32) => -2147483647.0,
        NcVariableType::Int(IntType::U32) => 4294967295.0,
        NcVariableType::Float(FloatType::F64) => 9.969_209_968_386_869e36,
        _ => 9.969_21e36_f32 as f64,
    }
}

fn var_info(var: &Variable, path: String, dims: Vec<DimInfo>, concat: bool) -> VarInfo {
    let num = |n: &str| attr_numbers(var, n);
    let mut missing: Vec<f64> = num("missing_value").into_iter().chain(num("_FillValue")).collect();
    if missing.is_empty() {
        missing.push(default_fill(&var.vartype()));
    }
    let range = num("valid_range");
    let (valid_min, valid_max) = if range.len() == 2 {
        (Some(range[0]), Some(range[1]))
    } else {
        (num("valid_min").first().copied(), num("valid_max").first().copied())
    };
    VarInfo {
        long_name: attr_string(var, "long_name"),
        units: attr_string(var, "units"),
        path,
        dims,
        concat,
        missing,
        valid_min,
        valid_max,
        scale: num("scale_factor").first().copied().unwrap_or(1.0),
        offset: num("add_offset").first().copied().unwrap_or(0.0),
    }
}

fn attr_string(var: &Variable, name: &str) -> Option<String> {
    match var.attribute_value(name)?.ok()? {
        AttributeValue::Str(s) => Some(s),
        AttributeValue::Strs(v) => Some(v.join(" ")),
        _ => None,
    }
}

fn attr_numbers(var: &Variable, name: &str) -> Vec<f64> {
    var.attribute_value(name)
        .and_then(|r| r.ok())
        .map(|v| attr_to_f64s(&v))
        .unwrap_or_default()
}

fn attr_to_f64s(v: &AttributeValue) -> Vec<f64> {
    use AttributeValue as A;
    match v {
        A::Uchar(x) => vec![*x as f64],
        A::Schar(x) => vec![*x as f64],
        A::Ushort(x) => vec![*x as f64],
        A::Short(x) => vec![*x as f64],
        A::Uint(x) => vec![*x as f64],
        A::Int(x) => vec![*x as f64],
        A::Ulonglong(x) => vec![*x as f64],
        A::Longlong(x) => vec![*x as f64],
        A::Float(x) => vec![*x as f64],
        A::Double(x) => vec![*x],
        A::Uchars(x) => x.iter().map(|&v| v as f64).collect(),
        A::Schars(x) => x.iter().map(|&v| v as f64).collect(),
        A::Ushorts(x) => x.iter().map(|&v| v as f64).collect(),
        A::Shorts(x) => x.iter().map(|&v| v as f64).collect(),
        A::Uints(x) => x.iter().map(|&v| v as f64).collect(),
        A::Ints(x) => x.iter().map(|&v| v as f64).collect(),
        A::Ulonglongs(x) => x.iter().map(|&v| v as f64).collect(),
        A::Longlongs(x) => x.iter().map(|&v| v as f64).collect(),
        A::Floats(x) => x.iter().map(|&v| v as f64).collect(),
        A::Doubles(x) => x.clone(),
        A::Str(_) | A::Strs(_) => vec![],
    }
}

fn fmt_attr(v: &AttributeValue) -> String {
    match v {
        AttributeValue::Str(s) => format!("\"{s}\""),
        AttributeValue::Strs(s) => format!("{s:?}"),
        other => attr_to_f64s(other)
            .iter()
            .map(|x| fmt_num(*x))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

pub fn fmt_num(v: f64) -> String {
    if v == 0.0 || (1e-3..1e6).contains(&v.abs()) {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.4e}")
    }
}

/// An `ncdump -h`-style summary of the first file.
fn header_text(f: &netcdf::File, paths: &[PathBuf]) -> String {
    let mut s = String::new();
    for p in paths {
        let _ = writeln!(s, "file: {}", p.display());
    }
    let _ = writeln!(s, "dimensions:");
    for d in f.dimensions() {
        let unl = if d.is_unlimited() { " (UNLIMITED)" } else { "" };
        let _ = writeln!(s, "    {} = {}{unl}", d.name(), d.len());
    }
    let _ = writeln!(s, "variables:");
    let mut vars = vec![];
    collect_var_paths(f.root().as_ref(), "", &mut vars);
    for path in vars {
        let Some(v) = f.variable(&path) else { continue };
        let dims: Vec<String> = v.dimensions().iter().map(|d| d.name()).collect();
        let _ = writeln!(s, "    {:?} {path}({})", v.vartype(), dims.join(", "));
        for a in v.attributes() {
            if let Ok(val) = a.value() {
                let _ = writeln!(s, "        {}:{} = {}", path, a.name(), fmt_attr(&val));
            }
        }
    }
    let _ = writeln!(s, "global attributes:");
    for a in f.attributes() {
        if let Ok(val) = a.value() {
            let _ = writeln!(s, "    :{} = {}", a.name(), fmt_attr(&val));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &std::path::Path, t0: f64) {
        let mut f = netcdf::create(path).unwrap();
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("lat", 2).unwrap();
        f.add_dimension("lon", 3).unwrap();
        let mut t = f.add_variable::<f64>("time", &["time"]).unwrap();
        t.put_attribute("units", "days since 2000-01-01").unwrap();
        t.put_values(&[t0, t0 + 1.0], 0..2).unwrap();
        let mut v = f.add_variable::<i16>("tas", &["time", "lat", "lon"]).unwrap();
        v.put_attribute("scale_factor", 0.5f32).unwrap();
        v.put_attribute("_FillValue", -999i16).unwrap();
        let data: Vec<i16> = (0..12)
            .map(|k| if k == 4 { -999 } else { k as i16 + t0 as i16 * 10 })
            .collect();
        v.put_values(&data, (0..2, 0..2, 0..3)).unwrap();
    }

    #[test]
    fn unpacks_concatenates_and_transposes() {
        let dir = std::env::temp_dir().join(format!("ncview-rs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.nc"), dir.join("b.nc"));
        write_file(&a, 0.0);
        write_file(&b, 2.0);
        let ds = Dataset::open(&[a, b]).unwrap();
        let vi = ds.vars.iter().position(|v| v.path == "tas").unwrap();
        let time = &ds.vars[vi].dims[0];
        assert_eq!(time.len, 4);
        assert_eq!(time.label(3), "2000-01-04 00:00:00");

        // Frame 0 from file a: values k*0.5, with the fill value masked.
        let s = ds.slice(vi, 2, 1, &[0, 0, 0]).unwrap();
        assert_eq!((s.nx, s.ny), (3, 2));
        assert_eq!(s.data[1], 0.5);
        assert!(s.data[4].is_nan());

        // Frame 2 lives in file b; with x=lat, y=lon the slice is transposed.
        let s = ds.slice(vi, 1, 2, &[2, 0, 0]).unwrap();
        assert_eq!((s.nx, s.ny), (2, 3));
        assert_eq!(s.data[2 * 2 + 1], (20.0 + 5.0) * 0.5);

        let ts = ds.series(vi, 0, &[0, 0, 1]).unwrap();
        assert_eq!(ts, vec![0.5, 3.5, 10.5, 13.5]);
        std::fs::remove_dir_all(dir).ok();
    }
}
