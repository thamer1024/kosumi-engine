//! A tabulated distribution, interpolated linearly. KataGo 1.18.1
//! `cpp/search/distributiontable.cpp` and `distributiontable.h`.

/// Density and distribution function at evenly spaced points from `min_z` to `max_z`, 0 and
/// 1 at the ends. KataGo `DistributionTable`.
#[derive(Debug, Clone)]
pub struct DistributionTable {
    pdf_table: Vec<f64>,
    cdf_table: Vec<f64>,
    min_z: f64,
    max_z: f64,
}

impl DistributionTable {
    /// Tabulates `pdf` and `cdf` at `size` points. KataGo `DistributionTable::DistributionTable`.
    #[must_use]
    pub fn new(
        pdf: impl Fn(f64) -> f64,
        cdf: impl Fn(f64) -> f64,
        min_z: f64,
        max_z: f64,
        size: usize,
    ) -> Self {
        assert!(size >= 2, "a table needs both ends");
        let z = |i: usize| min_z + i as f64 * (max_z - min_z) / (size - 1) as f64;
        let pdf_table = (0..size)
            .map(|i| {
                if i == 0 || i == size - 1 {
                    0.0
                } else {
                    pdf(z(i))
                }
            })
            .collect();
        let cdf_table = (0..size)
            .map(|i| match i {
                0 => 0.0,
                _ if i == size - 1 => 1.0,
                _ => cdf(z(i)),
            })
            .collect();
        Self {
            pdf_table,
            cdf_table,
            min_z,
            max_z,
        }
    }

    /// Interpolates `table` at `z`, with `below` and `above` outside it.
    fn interpolate(&self, table: &[f64], z: f64, below: f64, above: f64) -> f64 {
        let size = table.len();
        let d = (size - 1) as f64 * (z - self.min_z) / (self.max_z - self.min_z);
        if d <= 0.0 {
            return below;
        }
        let idx = d as usize;
        if idx >= size - 1 {
            return above;
        }
        let lambda = d - idx as f64;
        table[idx] + lambda * (table[idx + 1] - table[idx])
    }

    /// The density at `z`. KataGo `DistributionTable::getPdf`.
    #[must_use]
    pub fn pdf(&self, z: f64) -> f64 {
        self.interpolate(&self.pdf_table, z, 0.0, 0.0)
    }

    /// The distribution function at `z`. KataGo `DistributionTable::getCdf`.
    #[must_use]
    pub fn cdf(&self, z: f64) -> f64 {
        self.interpolate(&self.cdf_table, z, 0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::fancymath::{tdist_cdf, tdist_pdf};

    #[test]
    fn table_interpolates_the_t_distribution() {
        let t = DistributionTable::new(
            |z| tdist_pdf(z, 3.0),
            |z| tdist_cdf(z, 3.0),
            -50.0,
            50.0,
            2000,
        );
        assert_eq!(t.cdf(-60.0), 0.0);
        assert_eq!(t.cdf(60.0), 1.0);
        assert!((t.cdf(0.0) - 0.5).abs() < 1e-3);
        assert!((t.cdf(1.0) - tdist_cdf(1.0, 3.0)).abs() < 1e-3);
        assert!((t.pdf(0.5) - tdist_pdf(0.5, 3.0)).abs() < 1e-3);
    }
}
