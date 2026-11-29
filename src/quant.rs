use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum Quant {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
}

impl Quant {
    pub const ALL: &[Quant] = &[
        Quant::F32,
        Quant::F16,
        Quant::BF16,
        Quant::Q4_0,
        Quant::Q4_1,
        Quant::Q5_0,
        Quant::Q5_1,
        Quant::Q8_0,
        Quant::Q2_K,
        Quant::Q3_K,
        Quant::Q4_K,
        Quant::Q5_K,
        Quant::Q6_K,
        Quant::IQ1_S,
        Quant::IQ1_M,
        Quant::IQ2_XXS,
        Quant::IQ2_XS,
        Quant::IQ2_S,
        Quant::IQ3_XXS,
        Quant::IQ3_S,
        Quant::IQ4_NL,
        Quant::IQ4_XS,
    ];

    /// Formats whose ggml_quantize_chunk output is proven byte-identical to stock
    /// llama-quantize (scripts/byte_identity.py, normalized imatrix, 2026-11-22).
    /// The DP proxy menu must stay inside this set until new formats pass the gate.
    pub const VERIFIED: &[Quant] = &[
        Quant::Q8_0,
        Quant::Q6_K,
        Quant::Q5_K,
        Quant::Q4_K,
        Quant::Q3_K,
        Quant::Q2_K,
        Quant::IQ2_XXS,
        Quant::IQ3_S,
        Quant::IQ4_XS,
    ];

    pub fn from_ggml_id(id: u32) -> Option<Quant> {
        Some(match id {
            0 => Quant::F32,
            1 => Quant::F16,
            2 => Quant::Q4_0,
            3 => Quant::Q4_1,
            6 => Quant::Q5_0,
            7 => Quant::Q5_1,
            8 => Quant::Q8_0,
            10 => Quant::Q2_K,
            11 => Quant::Q3_K,
            12 => Quant::Q4_K,
            13 => Quant::Q5_K,
            14 => Quant::Q6_K,
            16 => Quant::IQ2_XXS,
            17 => Quant::IQ2_XS,
            18 => Quant::IQ3_XXS,
            19 => Quant::IQ1_S,
            20 => Quant::IQ4_NL,
            21 => Quant::IQ3_S,
            22 => Quant::IQ2_S,
            23 => Quant::IQ4_XS,
            29 => Quant::IQ1_M,
            30 => Quant::BF16,
            _ => return None,
        })
    }

    pub fn ggml_id(self) -> u32 {
        match self {
            Quant::F32 => 0,
            Quant::F16 => 1,
            Quant::Q4_0 => 2,
            Quant::Q4_1 => 3,
            Quant::Q5_0 => 6,
            Quant::Q5_1 => 7,
            Quant::Q8_0 => 8,
            Quant::Q2_K => 10,
            Quant::Q3_K => 11,
            Quant::Q4_K => 12,
            Quant::Q5_K => 13,
            Quant::Q6_K => 14,
            Quant::IQ2_XXS => 16,
            Quant::IQ2_XS => 17,
            Quant::IQ3_XXS => 18,
            Quant::IQ1_S => 19,
            Quant::IQ4_NL => 20,
            Quant::IQ3_S => 21,
            Quant::IQ2_S => 22,
            Quant::IQ4_XS => 23,
            Quant::IQ1_M => 29,
            Quant::BF16 => 30,
        }
    }

    pub fn from_name(s: &str) -> Option<Quant> {
        let u = s.to_ascii_uppercase();
        Quant::ALL.iter().copied().find(|q| q.name() == u)
    }

    pub fn name(self) -> &'static str {
        match self {
            Quant::F32 => "F32",
            Quant::F16 => "F16",
            Quant::BF16 => "BF16",
            Quant::Q4_0 => "Q4_0",
            Quant::Q4_1 => "Q4_1",
            Quant::Q5_0 => "Q5_0",
            Quant::Q5_1 => "Q5_1",
            Quant::Q8_0 => "Q8_0",
            Quant::Q2_K => "Q2_K",
            Quant::Q3_K => "Q3_K",
            Quant::Q4_K => "Q4_K",
            Quant::Q5_K => "Q5_K",
            Quant::Q6_K => "Q6_K",
            Quant::IQ1_S => "IQ1_S",
            Quant::IQ1_M => "IQ1_M",
            Quant::IQ2_XXS => "IQ2_XXS",
            Quant::IQ2_XS => "IQ2_XS",
            Quant::IQ2_S => "IQ2_S",
            Quant::IQ3_XXS => "IQ3_XXS",
            Quant::IQ3_S => "IQ3_S",
            Quant::IQ4_NL => "IQ4_NL",
            Quant::IQ4_XS => "IQ4_XS",
        }
    }

    /// (elements per block, bytes per block). bpw is always an exact multiple of 1/16.
    pub fn block(self) -> (u64, u64) {
        match self {
            Quant::F32 => (1, 4),
            Quant::F16 | Quant::BF16 => (1, 2),
            Quant::Q4_0 | Quant::IQ4_NL => (32, 18),
            Quant::Q4_1 => (32, 20),
            Quant::Q5_0 => (32, 22),
            Quant::Q5_1 => (32, 24),
            Quant::Q8_0 => (32, 34),
            Quant::Q2_K => (256, 84),
            Quant::Q3_K => (256, 110),
            Quant::Q4_K => (256, 144),
            Quant::Q5_K => (256, 176),
            Quant::Q6_K => (256, 210),
            Quant::IQ1_S => (256, 50),
            Quant::IQ1_M => (256, 56),
            Quant::IQ2_XXS => (256, 66),
            Quant::IQ2_XS => (256, 74),
            Quant::IQ2_S => (256, 82),
            Quant::IQ3_XXS => (256, 98),
            Quant::IQ3_S => (256, 110),
            Quant::IQ4_XS => (256, 136),
        }
    }

    /// bits per weight, in exact 1/16 units (all block formats are k/16 bpw).
    pub fn bpw16(self) -> u64 {
        let (n, b) = self.block();
        let x = b * 8 * 16;
        assert_eq!(x % n, 0, "{}: bpw not a multiple of 1/16", self.name());
        x / n
    }

    pub fn bpw(self) -> f64 {
        self.bpw16() as f64 / 16.0
    }

    pub fn checked_bytes_for(self, numel: u64) -> Option<u64> {
        let (n, b) = self.block();
        if !numel.is_multiple_of(n) {
            return None;
        }
        numel.checked_div(n)?.checked_mul(b)
    }

    pub fn bytes_for(self, numel: u64) -> u64 {
        self.checked_bytes_for(numel)
            .expect("invalid tensor size for quant format")
    }

    /// Minimum row-length (ne0) divisibility, mirroring ggml-quants.c block requirements.
    pub fn row_div(self) -> u64 {
        let (n, _) = self.block();
        n
    }

    pub fn compatible(self, ne0: u64) -> bool {
        ne0.is_multiple_of(self.row_div())
    }

    /// I-quants below 4 bpw hard-require an importance matrix in llama-quantize.
    pub fn needs_imatrix(self) -> bool {
        matches!(
            self,
            Quant::IQ1_S
                | Quant::IQ1_M
                | Quant::IQ2_XXS
                | Quant::IQ2_XS
                | Quant::IQ2_S
                | Quant::IQ3_XXS
                | Quant::IQ3_S
        )
    }

    /// What stock llama-quantize tensor_type_fallback silently does when ne0 % block != 0.
    /// Verified against master src/llama-quant.cpp (2026-11): K-quants step up one notch,
    /// I-quants fall to IQ4_NL, still-incompatible rows end at F16.
    pub fn silent_fallback(self) -> Option<Quant> {
        match self {
            Quant::Q2_K | Quant::Q3_K => Some(Quant::Q4_0),
            Quant::Q4_K => Some(Quant::Q5_0),
            Quant::Q5_K => Some(Quant::Q5_1),
            Quant::Q6_K => Some(Quant::Q8_0),
            Quant::IQ1_S
            | Quant::IQ1_M
            | Quant::IQ2_XXS
            | Quant::IQ2_XS
            | Quant::IQ2_S
            | Quant::IQ3_XXS
            | Quant::IQ3_S
            | Quant::IQ4_XS => Some(Quant::IQ4_NL),
            _ => None,
        }
    }
}

impl fmt::Display for Quant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HwProfile {
    CudaBatch,
    CudaSingle,
    Metal,
    CpuIk,
    ArmKleidi,
}

impl HwProfile {
    pub fn from_name(s: &str) -> Option<HwProfile> {
        Some(match s {
            "cuda-batch" => HwProfile::CudaBatch,
            "cuda-single" | "cuda" => HwProfile::CudaSingle,
            "metal" => HwProfile::Metal,
            "cpu-ik" => HwProfile::CpuIk,
            "arm-kleidi" => HwProfile::ArmKleidi,
            _ => return None,
        })
    }
    /// Hard hardware menus (no soft penalties): measured kernel cliffs, not guesses.
    /// cuda-batch: I-quants above 3.4 bpw lose ~27% throughput at concurrency (Ornith c16).
    /// arm-kleidi: fast kernels exist only for Q4_0/Q8_0; everything else falls off a cliff.
    pub fn allows(self, q: Quant) -> bool {
        let iq = q.name().starts_with("IQ");
        match self {
            HwProfile::CudaBatch => !(iq && q.bpw16() > 55),
            HwProfile::CudaSingle | HwProfile::Metal => true,
            HwProfile::CpuIk => !iq || q.bpw16() <= 55,
            HwProfile::ArmKleidi => matches!(
                q,
                Quant::Q4_0 | Quant::Q8_0 | Quant::F16 | Quant::F32 | Quant::BF16
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cuda,
    Metal,
    Vulkan,
    CpuAvx,
    ArmKleidi,
}

impl Backend {
    pub fn from_name(s: &str) -> Option<Backend> {
        Some(match s.to_ascii_lowercase().as_str() {
            "cuda" => Backend::Cuda,
            "metal" => Backend::Metal,
            "vulkan" => Backend::Vulkan,
            "cpu" | "cpu-avx" | "cpu_avx" => Backend::CpuAvx,
            "arm" | "arm-kleidi" | "arm_kleidi" | "kleidi" => Backend::ArmKleidi,
            _ => return None,
        })
    }

    /// Multiplicative speed penalty relative to the backend's fastest path at equal bpw.
    /// 1.0 = native fast kernels; >1 = slower; INFINITY = forbidden (no fast kernels at all).
    /// Calibrated from ik_llama.cpp #8, KleidiAI reports and arXiv:2609.14864; refine with llama-bench.
    pub fn kernel_penalty(self, q: Quant) -> f64 {
        let iquant = q.name().starts_with("IQ");
        match self {
            Backend::Cuda => match q {
                Quant::IQ1_S | Quant::IQ1_M => 1.6,
                Quant::IQ2_XXS | Quant::IQ2_XS | Quant::IQ2_S => 1.35,
                Quant::IQ3_XXS | Quant::IQ3_S => 1.2,
                _ => 1.0,
            },
            Backend::Metal => match q {
                Quant::IQ1_S | Quant::IQ1_M | Quant::IQ2_XXS | Quant::IQ2_XS => 1.5,
                Quant::IQ2_S | Quant::IQ3_XXS => 1.3,
                Quant::IQ3_S | Quant::IQ4_XS => 1.1,
                _ => 1.0,
            },
            Backend::Vulkan => match q {
                _ if iquant => 1.4,
                Quant::Q3_K | Quant::Q2_K => 1.15,
                _ => 1.0,
            },
            Backend::CpuAvx => match q {
                Quant::IQ1_S
                | Quant::IQ1_M
                | Quant::IQ2_XXS
                | Quant::IQ2_XS
                | Quant::IQ2_S
                | Quant::IQ3_XXS
                | Quant::IQ3_S => 2.5,
                Quant::IQ4_NL | Quant::IQ4_XS => 1.2,
                _ => 1.0,
            },
            Backend::ArmKleidi => match q {
                Quant::Q4_0 | Quant::Q8_0 => 1.0,
                _ if iquant => f64::INFINITY,
                Quant::Q4_K | Quant::Q5_K | Quant::Q6_K => 1.8,
                Quant::Q2_K | Quant::Q3_K => 2.8,
                _ => 1.3,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpw_matches_published_values() {
        let expect: &[(Quant, f64)] = &[
            (Quant::F32, 32.0),
            (Quant::F16, 16.0),
            (Quant::BF16, 16.0),
            (Quant::Q4_0, 4.5),
            (Quant::Q4_1, 5.0),
            (Quant::Q5_0, 5.5),
            (Quant::Q5_1, 6.0),
            (Quant::Q8_0, 8.5),
            (Quant::Q2_K, 2.625),
            (Quant::Q3_K, 3.4375),
            (Quant::Q4_K, 4.5),
            (Quant::Q5_K, 5.5),
            (Quant::Q6_K, 6.5625),
            (Quant::IQ1_S, 1.5625),
            (Quant::IQ1_M, 1.75),
            (Quant::IQ2_XXS, 2.0625),
            (Quant::IQ2_XS, 2.3125),
            (Quant::IQ2_S, 2.5625),
            (Quant::IQ3_XXS, 3.0625),
            (Quant::IQ3_S, 3.4375),
            (Quant::IQ4_NL, 4.5),
            (Quant::IQ4_XS, 4.25),
        ];
        for (q, bpw) in expect {
            assert!(
                (q.bpw() - bpw).abs() < 1e-9,
                "{}: {} != {}",
                q,
                q.bpw(),
                bpw
            );
        }
    }

    #[test]
    fn divisibility_mirror() {
        assert!(Quant::Q4_K.compatible(5120));
        assert!(!Quant::Q4_K.compatible(151936)); // llama-2-7b vocab row, not /256
        assert!(Quant::Q4_0.compatible(151936));
        assert!(Quant::IQ4_NL.compatible(4096));
        assert!(!Quant::IQ4_XS.compatible(4096 + 32));
        assert_eq!(Quant::Q4_K.silent_fallback(), Some(Quant::Q5_0));
        assert_eq!(Quant::Q5_K.silent_fallback(), Some(Quant::Q5_1));
    }

    #[test]
    fn ggml_id_roundtrip() {
        for q in Quant::ALL {
            assert_eq!(Quant::from_ggml_id(q.ggml_id()), Some(*q));
            assert_eq!(Quant::from_name(q.name()), Some(*q));
        }
    }

    #[test]
    fn kleidi_forbids_iquants() {
        assert!(Backend::ArmKleidi
            .kernel_penalty(Quant::IQ3_S)
            .is_infinite());
        assert_eq!(Backend::ArmKleidi.kernel_penalty(Quant::Q4_0), 1.0);
    }
}
