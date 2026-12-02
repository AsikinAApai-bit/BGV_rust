//! Negacyclic NTT over `Z_q[X]/(X^N + 1)`.
//!
//! The forward transform evaluates a polynomial `a(X)` at the `N` odd
//! powers of a primitive `2N`-th root of unity `psi`, so that polynomial
//! multiplication modulo `X^N + 1` becomes pointwise multiplication.
//!
//! Layout conventions (fixed here so the GPU backend can match them):
//! - **Forward**: natural-order input, **bit-reversed** output. Output slot
//!   `i` holds `a(psi^(2*bitrev(i) + 1))`.
//! - **Inverse**: bit-reversed input, natural-order output, scaled by `N^-1`.
//!
//! The "merged" formulation folds the `psi^j` pre-twist into the butterfly
//! twiddles: Cooley–Tukey butterflies forward and Gentleman–Sande
//! butterflies inverse, with twiddles stored in bit-reversed order. This is
//! the layout described by Longa and Naehrig (2016) for lattice NTTs.
//! Twiddle products use Shoup multiplication with precomputed companions.

use crate::modular::Modulus;
use crate::primes::primitive_root_of_unity;
use crate::util::bit_reverse;

/// Precomputed tables for one `(N, q)` pair.
#[derive(Clone, Debug)]
pub struct NttTable {
    n: usize,
    log_n: u32,
    modulus: Modulus,
    psi: u64,
    /// `psi^bitrev(k)` for `k in 0..N`.
    psi_rev: Vec<u64>,
    psi_rev_shoup: Vec<u64>,
    /// `psi^-bitrev(k)` for `k in 0..N`.
    inv_psi_rev: Vec<u64>,
    inv_psi_rev_shoup: Vec<u64>,
    n_inv: u64,
    n_inv_shoup: u64,
}

impl NttTable {
    /// Builds tables for ring degree `n` (power of two, `>= 2`) and prime
    /// `q ≡ 1 (mod 2n)`, using the canonical root from
    /// [`primitive_root_of_unity`].
    pub fn new(n: usize, q: u64) -> Self {
        assert!(
            n.is_power_of_two() && n >= 2,
            "n must be a power of two >= 2"
        );
        let psi = primitive_root_of_unity(2 * n as u64, q);
        Self::with_root(n, q, psi)
    }

    /// Builds tables with an explicit primitive `2n`-th root `psi`.
    pub fn with_root(n: usize, q: u64, psi: u64) -> Self {
        assert!(
            n.is_power_of_two() && n >= 2,
            "n must be a power of two >= 2"
        );
        let m = Modulus::new(q);
        assert_eq!(
            m.pow(psi, n as u64),
            q - 1,
            "psi must be a primitive 2n-th root of unity"
        );
        let log_n = n.trailing_zeros();
        let psi_inv = m.inv(psi).expect("psi invertible");

        let mut pow = vec![0u64; n];
        let mut inv_pow = vec![0u64; n];
        let (mut p, mut ip) = (1u64, 1u64);
        for k in 0..n {
            pow[k] = p;
            inv_pow[k] = ip;
            p = m.mul(p, psi);
            ip = m.mul(ip, psi_inv);
        }
        let psi_rev: Vec<u64> = (0..n).map(|k| pow[bit_reverse(k, log_n)]).collect();
        let inv_psi_rev: Vec<u64> = (0..n).map(|k| inv_pow[bit_reverse(k, log_n)]).collect();
        let psi_rev_shoup = psi_rev.iter().map(|&w| m.shoup(w)).collect();
        let inv_psi_rev_shoup = inv_psi_rev.iter().map(|&w| m.shoup(w)).collect();
        let n_inv = m.inv(n as u64).expect("n invertible mod q");

        Self {
            n,
            log_n,
            modulus: m,
            psi,
            psi_rev,
            psi_rev_shoup,
            inv_psi_rev,
            inv_psi_rev_shoup,
            n_inv,
            n_inv_shoup: m.shoup(n_inv),
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn log_n(&self) -> u32 {
        self.log_n
    }
    pub fn modulus(&self) -> &Modulus {
        &self.modulus
    }
    pub fn psi(&self) -> u64 {
        self.psi
    }
    /// Forward twiddles `psi^bitrev(k)`; exposed so other backends can
    /// upload the exact same tables.
    pub fn psi_rev(&self) -> (&[u64], &[u64]) {
        (&self.psi_rev, &self.psi_rev_shoup)
    }
    /// Inverse twiddles `psi^-bitrev(k)` and their Shoup companions.
    pub fn inv_psi_rev(&self) -> (&[u64], &[u64]) {
        (&self.inv_psi_rev, &self.inv_psi_rev_shoup)
    }
    /// `N^-1 mod q` and its Shoup companion.
    pub fn n_inv(&self) -> (u64, u64) {
        (self.n_inv, self.n_inv_shoup)
    }

    /// In-place forward negacyclic NTT. Input natural order, entries in
    /// `[0, q)`; output bit-reversed order.
    pub fn forward(&self, a: &mut [u64]) {
        assert_eq!(a.len(), self.n);
        let m = &self.modulus;
        let mut t = self.n;
        let mut groups = 1;
        while groups < self.n {
            t >>= 1;
            for i in 0..groups {
                let w = self.psi_rev[groups + i];
                let ws = self.psi_rev_shoup[groups + i];
                let j1 = 2 * i * t;
                for j in j1..j1 + t {
                    let u = a[j];
                    let v = m.mul_shoup(a[j + t], w, ws);
                    a[j] = m.add(u, v);
                    a[j + t] = m.sub(u, v);
                }
            }
            groups <<= 1;
        }
    }

    /// In-place inverse negacyclic NTT. Input bit-reversed order; output
    /// natural order, scaled by `N^-1`, entries in `[0, q)`.
    pub fn inverse(&self, a: &mut [u64]) {
        assert_eq!(a.len(), self.n);
        let m = &self.modulus;
        let mut t = 1;
        let mut groups = self.n;
        while groups > 1 {
            let h = groups >> 1;
            let mut j1 = 0;
            for i in 0..h {
                let w = self.inv_psi_rev[h + i];
                let ws = self.inv_psi_rev_shoup[h + i];
                for j in j1..j1 + t {
                    let u = a[j];
                    let v = a[j + t];
                    a[j] = m.add(u, v);
                    a[j + t] = m.mul_shoup(m.sub(u, v), w, ws);
                }
                j1 += 2 * t;
            }
            t <<= 1;
            groups = h;
        }
        for x in a.iter_mut() {
            *x = m.mul_shoup(*x, self.n_inv, self.n_inv_shoup);
        }
    }
}
