//! Which Apple GPU this is and what it can do, from Metal Fused `mf_gpuinfo.h` (the
//! `metal-fused` branch of a KataGo fork), widened to the iPad's A-series chips (DIFFERENCES.md).
//!
//! - `simdgroup_matrix`: GPU family Apple7 (A14, M1) or later.
//! - Dynamic Caching: Apple9 (A17 Pro, M3) or later.
//! - The GPU's Neural Accelerators: A19 and M5 or later. The GPU family may not tell them apart
//!   (M5 is reported to give the older families), so the chip is read from the device's name,
//!   "Apple M<n>" or "Apple A<n>", as Metal Fused reads "Apple M<n>". An A-series chip counts as
//!   the M generation of the same GPU: A14 as M1, A15 and A16 as M2, A17 Pro as M3, A18 as
//!   M4, A19 as M5, and so on. Where the name says nothing, Apple10 counts as M5.
//!
//! `MF_GPU_GEN=<n>` sets the generation and `MF_GPU_CORES=<n>` the GPU's core count, as in
//! Metal Fused, to try other paths.

use std::fmt;

/// An Apple GPU and what it can do.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuInfo {
    /// `MTLDevice.name`, such as "Apple M3 Pro" or "Apple A17 Pro GPU".
    pub device_name: String,
    /// The M generation of the GPU (1 = M1 or A14), or 0 when not known.
    pub generation: u32,
    /// The chip as named, such as "M3 Pro" or "A17 Pro", or empty.
    pub chip: String,
    /// "", "Pro", "Max" or "Ultra".
    pub tier: String,
    /// Has `simdgroup_matrix` (Apple7 or later).
    pub simdgroup_matrix: bool,
    /// Has Dynamic Caching (Apple9 or later).
    pub dynamic_caching: bool,
    /// Has the GPU's Neural Accelerators (A19, M5 or later).
    pub neural_accelerators: bool,
    /// About how many GPU cores, to pick tile sizes.
    pub gpu_cores: u32,
    /// What the generation was read from: "device name", "GPU family", "MF_GPU_GEN" or
    /// "unknown".
    pub generation_source: &'static str,
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.device_name)?;
        if self.generation > 0 {
            let chip = if self.chip.is_empty() {
                format!("M{}", self.generation)
            } else {
                self.chip.clone()
            };
            write!(
                f,
                " ({chip}, M{} class, from {})",
                self.generation, self.generation_source
            )?;
        } else {
            write!(f, " (generation unknown)")?;
        }
        let yes = |b: bool| if b { "yes" } else { "no" };
        write!(
            f,
            " simdgroup_matrix={} dynamicCaching={} neuralAccelerators={} gpuCores~{}",
            yes(self.simdgroup_matrix),
            yes(self.dynamic_caching),
            yes(self.neural_accelerators),
            self.gpu_cores
        )
    }
}

/// A chip read from a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Chip {
    /// 'M' or 'A'.
    pub family: char,
    /// The number after the letter.
    pub number: u32,
    /// "", "Pro", "Max" or "Ultra".
    pub tier: String,
}

impl Chip {
    /// The M generation of the chip's GPU.
    pub(crate) fn generation(&self) -> u32 {
        match self.family {
            'M' => self.number,
            // A14 = M1, A15 and A16 = M2 (Apple8), A17 Pro = M3, A18 = M4, A19 = M5.
            _ => match self.number {
                0..=13 => 0,
                14 => 1,
                15 | 16 => 2,
                n => n - 14,
            },
        }
    }

    /// About how many GPU cores (Metal Fused: plain 10, Pro 18, Max 38, Ultra 76; the A
    /// series has 4 to 6).
    pub(crate) fn gpu_cores(&self) -> u32 {
        match (self.family, self.tier.as_str()) {
            ('A', "Pro") => 6,
            ('A', _) => 5,
            (_, "Ultra") => 76,
            (_, "Max") => 38,
            (_, "Pro") => 18,
            _ => 10,
        }
    }
}

/// Reads "Apple M<n>[ Pro|Max|Ultra]" or "Apple A<n>[ Pro|Bionic]" out of `name`, as Metal
/// Fused `mfParseAppleM` reads the first.
pub(crate) fn parse_chip(name: &str) -> Option<Chip> {
    let mut rest = name;
    while let Some(i) = rest.find("Apple ") {
        rest = &rest[i + "Apple ".len()..];
        let mut chars = rest.chars();
        let Some(family @ ('M' | 'A')) = chars.next() else {
            continue;
        };
        let digits: String = chars
            .as_str()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        let Ok(number) = digits.parse::<u32>() else {
            continue;
        };
        if number == 0 {
            continue;
        }
        let after = chars.as_str()[digits.len()..].trim_start();
        let word = after.split_whitespace().next().unwrap_or("");
        let tier = match word {
            "Pro" | "Max" | "Ultra" => word.to_owned(),
            _ => String::new(),
        };
        return Some(Chip {
            family,
            number,
            tier,
        });
    }
    None
}

/// The GPU families the device says it has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Families {
    /// `MTLGPUFamilyApple7`.
    pub apple7: bool,
    /// `MTLGPUFamilyApple9`.
    pub apple9: bool,
    /// `MTLGPUFamilyApple10`.
    pub apple10: bool,
}

/// Reads an environment variable as a positive number.
fn env_number(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
}

/// What a GPU named `device_name` with `families` can do. Metal Fused `mfDetectGpu`.
pub(crate) fn detect(device_name: &str, families: Families) -> GpuInfo {
    detect_with(
        device_name,
        families,
        env_number("MF_GPU_GEN"),
        env_number("MF_GPU_CORES"),
    )
}

fn detect_with(
    device_name: &str,
    families: Families,
    gen_override: Option<u32>,
    cores_override: Option<u32>,
) -> GpuInfo {
    let chip = parse_chip(device_name);
    let (generation, generation_source) = if let Some(g) = gen_override {
        (g, "MF_GPU_GEN")
    } else if let Some(g) = chip.as_ref().map(Chip::generation).filter(|&g| g > 0) {
        (g, "device name")
    } else if families.apple10 {
        (5, "GPU family")
    } else {
        (0, "unknown")
    };
    let gpu_cores = cores_override.unwrap_or_else(|| chip.as_ref().map_or(10, Chip::gpu_cores));
    GpuInfo {
        device_name: device_name.to_owned(),
        generation,
        chip: chip.as_ref().map_or_else(String::new, |c| {
            let tier = if c.tier.is_empty() {
                String::new()
            } else {
                format!(" {}", c.tier)
            };
            format!("{}{}{tier}", c.family, c.number)
        }),
        tier: chip.map(|c| c.tier).unwrap_or_default(),
        simdgroup_matrix: families.apple7,
        dynamic_caching: families.apple9,
        neural_accelerators: generation >= 5,
        gpu_cores,
        generation_source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Families = Families {
        apple7: true,
        apple9: true,
        apple10: false,
    };

    #[test]
    fn mac_names_read_as_metal_fused_reads_them() {
        let m3 = detect_with("Apple M3 Pro", ALL, None, None);
        assert_eq!((m3.generation, m3.tier.as_str()), (3, "Pro"));
        assert_eq!(m3.gpu_cores, 18);
        assert!(!m3.neural_accelerators);
        let m5 = detect_with("Apple M5", ALL, None, None);
        assert_eq!(m5.generation, 5);
        assert!(m5.neural_accelerators);
        assert_eq!(m5.gpu_cores, 10);
        let ultra = detect_with("Apple M2 Ultra", ALL, None, None);
        assert_eq!((ultra.generation, ultra.gpu_cores), (2, 76));
    }

    #[test]
    fn ipad_chips_count_as_the_m_generation_of_their_gpu() {
        for (name, generation, accel) in [
            ("Apple A14 GPU", 1, false),
            ("Apple A15 GPU", 2, false),
            ("Apple A16 GPU", 2, false),
            ("Apple A17 Pro GPU", 3, false),
            ("Apple A18 Pro GPU", 4, false),
            ("Apple A19 Pro GPU", 5, true),
            ("Apple M4 GPU", 4, false),
            ("Apple M5 GPU", 5, true),
        ] {
            let info = detect_with(name, ALL, None, None);
            assert_eq!(info.generation, generation, "{name}");
            assert_eq!(info.neural_accelerators, accel, "{name}");
            assert_eq!(info.generation_source, "device name", "{name}");
        }
        let a17 = detect_with("Apple A17 Pro GPU", ALL, None, None);
        assert_eq!((a17.chip.as_str(), a17.gpu_cores), ("A17 Pro", 6));
    }

    #[test]
    fn old_and_unknown_gpus() {
        let a12 = detect_with("Apple A12Z GPU", Families::default(), None, None);
        assert_eq!(a12.generation, 0);
        assert!(!a12.simdgroup_matrix);
        let unknown = detect_with("Some GPU", ALL, None, None);
        assert_eq!(
            (unknown.generation, unknown.generation_source),
            (0, "unknown")
        );
        let apple10 = Families {
            apple10: true,
            ..ALL
        };
        let by_family = detect_with("Some GPU", apple10, None, None);
        assert_eq!(
            (by_family.generation, by_family.generation_source),
            (5, "GPU family")
        );
        assert!(by_family.neural_accelerators);
        let forced = detect_with("Apple M1", ALL, Some(5), Some(30));
        assert_eq!((forced.generation, forced.gpu_cores), (5, 30));
        assert!(forced.neural_accelerators);
    }
}
