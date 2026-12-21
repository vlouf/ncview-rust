use std::path::Path;

pub type Rgb = [u8; 3];

#[derive(Clone)]
pub struct Colormap {
    pub name: String,
    pub colors: Vec<Rgb>,
}

macro_rules! builtin {
    ($($name:literal),* $(,)?) => {
        &[$(($name, include_str!(concat!("../colormaps/", $name, ".ncmap")))),*]
    };
}

const BUILTIN: &[(&str, &str)] = builtin!(
    "default",
    "detail",
    "ssec",
    "bright",
    "banded",
    "rainbow",
    "jet",
    "jaisnb",
    "jaisnc",
    "jaisnd",
    "jaison",
    "jaisn2",
    "manga",
    "roullet",
    "helix",
    "helix2",
    "hotres",
    "3gauss",
    "3saw",
    "extrema",
    "blu_red",
    "blue_red",
    "wheel",
    "bw",
    "HomeyerRainbow",
);

/// Parse ncview's `.ncmap` format: one "r g b" triple (0-255) per line.
pub fn parse_ncmap(name: &str, text: &str) -> Option<Colormap> {
    let colors: Vec<Rgb> = text
        .lines()
        .filter_map(|line| {
            let v: Vec<u8> = line.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            (v.len() >= 3).then(|| [v[0], v[1], v[2]])
        })
        .collect();
    (colors.len() >= 2).then(|| Colormap {
        name: name.to_string(),
        colors,
    })
}

/// Built-in maps followed by any `*.ncmap` files found in `extra_dirs`.
pub fn load_all(extra_dirs: &[&Path]) -> Vec<Colormap> {
    let mut maps: Vec<Colormap> = BUILTIN.iter().filter_map(|(n, t)| parse_ncmap(n, t)).collect();
    for dir in extra_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        let mut files: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "ncmap"))
            .collect();
        files.sort();
        for p in files {
            let name = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if let Some(cm) = std::fs::read_to_string(&p).ok().and_then(|t| parse_ncmap(&name, &t)) {
                maps.retain(|m| m.name != cm.name);
                maps.push(cm);
            }
        }
    }
    maps
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    Linear,
    Low,
    High,
    Log,
}

impl Transform {
    pub const ALL: [Transform; 4] = [Self::Linear, Self::Low, Self::High, Self::Log];

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Low => "Low (expand low end)",
            Self::High => "High (expand high end)",
            Self::Log => "Log",
        }
    }
}

pub struct Mapper<'a> {
    pub cmap: &'a Colormap,
    pub min: f64,
    pub max: f64,
    pub transform: Transform,
    pub invert: bool,
    pub missing: Rgb,
}

impl Mapper<'_> {
    /// Normalised position in [0, 1] after applying the transform.
    pub fn normalise(&self, v: f64) -> f64 {
        let span = self.max - self.min;
        let mut t = if span > 0.0 {
            ((v - self.min) / span).clamp(0.0, 1.0)
        } else {
            0.5
        };
        t = match self.transform {
            Transform::Linear => t,
            Transform::Low => t.sqrt(),
            Transform::High => t * t,
            Transform::Log => (1.0 + 999.0 * t).log10() / 3.0,
        };
        if self.invert { 1.0 - t } else { t }
    }

    pub fn color(&self, v: f32) -> Rgb {
        if v.is_nan() {
            return self.missing;
        }
        let n = self.cmap.colors.len();
        let idx = (self.normalise(v as f64) * (n - 1) as f64).round() as usize;
        self.cmap.colors[idx.min(n - 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_complete() {
        let maps = load_all(&[]);
        assert_eq!(maps.len(), BUILTIN.len());
        assert!(maps.iter().all(|m| m.colors.len() == 256));
    }

    #[test]
    fn mapping_edges_and_missing() {
        let cm = parse_ncmap("t", "0 0 0\n255 255 255\n").unwrap();
        let mut m = Mapper {
            cmap: &cm,
            min: 0.0,
            max: 10.0,
            transform: Transform::Linear,
            invert: false,
            missing: [1, 2, 3],
        };
        assert_eq!(m.color(-5.0), [0, 0, 0]);
        assert_eq!(m.color(50.0), [255, 255, 255]);
        assert_eq!(m.color(f32::NAN), [1, 2, 3]);
        m.invert = true;
        assert_eq!(m.color(0.0), [255, 255, 255]);
    }
}
