//! Backend abstraction for the NTT.
//!
//! [`CpuBackend`] is the reference. A later CUDA backend will implement the
//! same trait, use the twiddle tables exposed by [`NttTable`], and be
//! tested for bit-exact agreement with the CPU backend.

use crate::ntt::NttTable;
use crate::rns::RnsBasis;

pub trait NttBackend {
    /// Human-readable backend name (e.g. "cpu", "cuda:Tesla T4").
    fn name(&self) -> String;

    /// Forward NTT of one limb, in place (natural in, bit-reversed out).
    fn forward(&self, table: &NttTable, a: &mut [u64]);

    /// Inverse NTT of one limb, in place (bit-reversed in, natural out).
    fn inverse(&self, table: &NttTable, a: &mut [u64]);

    /// Forward NTT of every limb of a limb-major RNS polynomial.
    /// GPU backends should override this to launch one batched kernel.
    fn forward_rns(&self, basis: &RnsBasis, data: &mut [u64]) {
        let n = basis.n();
        assert_eq!(data.len(), n * basis.len());
        for (limb, table) in data.chunks_exact_mut(n).zip(basis.tables()) {
            self.forward(table, limb);
        }
    }

    /// Inverse NTT of every limb of a limb-major RNS polynomial.
    fn inverse_rns(&self, basis: &RnsBasis, data: &mut [u64]) {
        let n = basis.n();
        assert_eq!(data.len(), n * basis.len());
        for (limb, table) in data.chunks_exact_mut(n).zip(basis.tables()) {
            self.inverse(table, limb);
        }
    }
}

/// Single-threaded CPU reference backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl NttBackend for CpuBackend {
    fn name(&self) -> String {
        "cpu".to_string()
    }
    fn forward(&self, table: &NttTable, a: &mut [u64]) {
        table.forward(a);
    }
    fn inverse(&self, table: &NttTable, a: &mut [u64]) {
        table.inverse(a);
    }
}
