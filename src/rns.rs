//! Residue number system (RNS) basis: one NTT table per prime limb.
//!
//! A polynomial with a large modulus `Q = q_0 * q_1 * ... * q_{L-1}` is
//! stored as `L` residue polynomials ("limbs"), each reduced mod one
//! word-sized prime. Layout is limb-major: limb `l` occupies
//! `data[l*N .. (l+1)*N]`. This contiguous layout is also what a GPU
//! backend will copy to device memory in one transfer.
//!
//! CRT reconstruction and basis extension are not implemented yet; BGV
//! will need them later for modulus switching.

use crate::ntt::NttTable;
use crate::primes::ntt_primes;

#[derive(Clone, Debug)]
pub struct RnsBasis {
    n: usize,
    tables: Vec<NttTable>,
}

impl RnsBasis {
    /// Builds a basis from explicit primes (each must be `≡ 1 mod 2n`).
    pub fn new(n: usize, primes: &[u64]) -> Self {
        assert!(!primes.is_empty());
        let tables = primes.iter().map(|&q| NttTable::new(n, q)).collect();
        Self { n, tables }
    }

    /// Builds a basis of `limbs` distinct generated primes of `bits` bits.
    pub fn generate(n: usize, bits: u32, limbs: usize) -> Self {
        Self::new(n, &ntt_primes(bits, n, limbs))
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn len(&self) -> usize {
        self.tables.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }
    pub fn tables(&self) -> &[NttTable] {
        &self.tables
    }
    pub fn primes(&self) -> Vec<u64> {
        self.tables.iter().map(|t| t.modulus().value()).collect()
    }
}
