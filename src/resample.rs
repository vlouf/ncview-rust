//! Interpolation of a 2D field in data space (before the colormap), like
//! matplotlib's `interpolation_stage='data'`. Blending values instead of colours
//! keeps every pixel on the colormap.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Interp {
    Nearest,
    Bilinear,
    Bicubic,
}

impl Interp {
    pub const ALL: [Interp; 3] = [Self::Nearest, Self::Bilinear, Self::Bicubic];

    pub fn label(self) -> &'static str {
        match self {
            Self::Nearest => "Nearest",
            Self::Bilinear => "Bilinear",
            Self::Bicubic => "Bicubic",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }
}

/// A row-major `nx` × `ny` field. Missing values are NaN.
pub struct Field<'a> {
    pub data: &'a [f32],
    pub nx: usize,
    pub ny: usize,
}

impl Field<'_> {
    #[inline]
    fn at(&self, i: isize, j: isize) -> f32 {
        let i = i.clamp(0, self.nx as isize - 1) as usize;
        let j = j.clamp(0, self.ny as isize - 1) as usize;
        self.data[j * self.nx + i]
    }

    /// Value at continuous cell-centre coordinates: `(0, 0)` is the centre of the
    /// first cell, `(nx - 1, ny - 1)` the centre of the last. Edges are clamped.
    ///
    /// Missing values are never blended: if a needed neighbour is missing, the
    /// sample falls back to a lower order (bicubic → bilinear → nearest), so
    /// missing areas keep hard edges.
    pub fn sample(&self, x: f32, y: f32, mode: Interp) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (i, j) = (x0 as isize, y0 as isize);
        let nearest = || self.at(x.round() as isize, y.round() as isize);
        if mode == Interp::Nearest {
            return nearest();
        }

        let quad = [
            self.at(i, j),
            self.at(i + 1, j),
            self.at(i, j + 1),
            self.at(i + 1, j + 1),
        ];
        if quad.iter().any(|v| v.is_nan()) {
            return nearest();
        }
        if mode == Interp::Bicubic {
            let mut rows = [0f32; 4];
            let mut ok = true;
            for (r, row) in rows.iter_mut().enumerate() {
                let jj = j - 1 + r as isize;
                let p = [
                    self.at(i - 1, jj),
                    self.at(i, jj),
                    self.at(i + 1, jj),
                    self.at(i + 2, jj),
                ];
                ok &= p.iter().all(|v| !v.is_nan());
                *row = catmull_rom(p, fx);
            }
            if ok {
                // Clamped to the surrounding 2×2 cells, so sharp gradients don't ring.
                let lo = quad.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = quad.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                return catmull_rom(rows, fy).clamp(lo, hi);
            }
        }
        let top = quad[0] + (quad[1] - quad[0]) * fx;
        let bot = quad[2] + (quad[3] - quad[2]) * fx;
        top + (bot - top) * fy
    }
}

#[inline]
fn catmull_rom(p: [f32; 4], t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * (2.0 * p[1]
        + (p[2] - p[0]) * t
        + (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]) * t2
        + (3.0 * p[1] - p[0] - 3.0 * p[2] + p[3]) * t3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(data: &[f32], nx: usize) -> Field<'_> {
        Field {
            data,
            nx,
            ny: data.len() / nx,
        }
    }

    #[test]
    fn hits_cell_centres_exactly() {
        let d: Vec<f32> = (0..16).map(|v| (v * v) as f32).collect();
        let f = field(&d, 4);
        for mode in Interp::ALL {
            for j in 0..4 {
                for i in 0..4 {
                    assert_eq!(f.sample(i as f32, j as f32, mode), d[j * 4 + i], "{mode:?}");
                }
            }
        }
    }

    #[test]
    fn linear_ramp_is_reproduced() {
        let d: Vec<f32> = (0..25).map(|v| (v % 5) as f32).collect();
        let f = field(&d, 5);
        assert!((f.sample(1.25, 2.0, Interp::Bilinear) - 1.25).abs() < 1e-6);
        assert!((f.sample(1.25, 2.0, Interp::Bicubic) - 1.25).abs() < 1e-6);
    }

    #[test]
    fn bicubic_does_not_overshoot_a_step() {
        let d = [0., 0., 1., 1., 0., 0., 1., 1.];
        let f = field(&d, 4);
        for k in 0..=10 {
            let v = f.sample(k as f32 * 0.3, 0.5, Interp::Bicubic);
            assert!((0.0..=1.0).contains(&v), "{v}");
        }
    }

    #[test]
    fn missing_values_are_not_blended() {
        let d = [1., f32::NAN, 3., 4.];
        let f = field(&d, 2);
        for mode in [Interp::Bilinear, Interp::Bicubic] {
            assert_eq!(f.sample(0.2, 0.2, mode), 1.0);
            assert!(f.sample(0.8, 0.2, mode).is_nan());
            assert_eq!(f.sample(0.2, 0.8, mode), 3.0);
        }
    }
}
