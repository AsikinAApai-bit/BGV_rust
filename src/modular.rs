//! Word-sized modular arithmetic for moduli `q < 2^62`.
//!
//! Two reduction strategies are provided:
//! - **Barrett reduction** of a full 128-bit product (`mul`), used for
//!   general products where neither operand is known in advance.
//! - **Shoup multiplication** (`mul_shoup`), used when one operand (an NTT
//!   twiddle factor) is fixed and a companion value `floor(w * 2^64 / q)`
//!   can be precomputed. This is the form a GPU kernel will also use.
//!
//! The 62-bit bound is a design choice (not a hard math limit): it leaves
//! headroom for lazy reduction and matches the bound common in RNS-based
//! FHE libraries. Values are always kept fully reduced in `[0, q)` here;
//! lazy reduction is a later optimisation.

/// Largest supported modulus bit width.
pub const MAX_MODULUS_BITS: u32 = 62;

/// A modulus `q` with precomputed Barrett constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modulus {
    q: u64,
    /// Bit length of `q`, i.e. `2^(k-1) <= q < 2^k`.
    k: u32,
    /// Barrett constant `floor(2^(2k) / q)`, fits in `k + 1 <= 63` bits.
    mu: u64,
}

impl Modulus {
    /// Creates a modulus. Panics if `q < 2` or `q >= 2^62`.
    pub fn new(q: u64) -> Self {
        assert!(q >= 2, "modulus must be at least 2");
        let k = 64 - q.leading_zeros();
        assert!(
            k <= MAX_MODULUS_BITS,
            "modulus must be below 2^{MAX_MODULUS_BITS}"
        );
        let mu = ((1u128 << (2 * k)) / q as u128) as u64;
        Self { q, k, mu }
    }

    #[inline]
    pub fn value(&self) -> u64 {
        self.q
    }

    #[inline]
    pub fn bits(&self) -> u32 {
        self.k
    }

    /// `a + b mod q`, inputs in `[0, q)`.
    #[inline]
    pub fn add(&self, a: u64, b: u64) -> u64 {
        debug_assert!(a < self.q && b < self.q);
        let s = a + b; // < 2^63, no overflow
        if s >= self.q {
            s - self.q
        } else {
            s
        }
    }

    /// `a - b mod q`, inputs in `[0, q)`.
    #[inline]
    pub fn sub(&self, a: u64, b: u64) -> u64 {
        debug_assert!(a < self.q && b < self.q);
        if a >= b {
            a - b
        } else {
            a + self.q - b
        }
    }

    /// `-a mod q`, input in `[0, q)`.
    #[inline]
    pub fn neg(&self, a: u64) -> u64 {
        debug_assert!(a < self.q);
        if a == 0 {
            0
        } else {
            self.q - a
        }
    }

    /// Reduces any `u64` into `[0, q)`.
    #[inline]
    pub fn reduce_u64(&self, a: u64) -> u64 {
        self.reduce_u128(a as u128)
    }

    /// Barrett reduction of `x < q^2` (in particular any product of two
    /// reduced values) into `[0, q)`.
    ///
    /// With `k = bits(q)` and `mu = floor(2^(2k)/q)`, the estimate
    /// `qhat = ((x >> (k-1)) * mu) >> (k+1)` satisfies
    /// `x - qhat*q < 3q`, so at most two corrections are needed.
    /// The intermediate `(x >> (k-1)) * mu` is below `2^(k+1) * 2^(k+1)`,
    /// i.e. at most `2^126`, so it fits in a `u128`.
    #[inline]
    pub fn reduce_u128(&self, x: u128) -> u64 {
        let q = self.q as u128;
        if x >= q * q {
            // Outside Barrett's precondition: fall back (only reachable from
            // reduce_u64 with tiny q, or misuse). Kept for safety.
            return (x % q) as u64;
        }
        let k = self.k;
        let qhat = ((x >> (k - 1)) * self.mu as u128) >> (k + 1);
        let mut r = x - qhat * q;
        if r >= q {
            r -= q;
        }
        if r >= q {
            r -= q;
        }
        debug_assert!(r < q);
        r as u64
    }

    /// `a * b mod q`, inputs in `[0, q)`.
    #[inline]
    pub fn mul(&self, a: u64, b: u64) -> u64 {
        debug_assert!(a < self.q && b < self.q);
        self.reduce_u128(a as u128 * b as u128)
    }

    /// Precomputes the Shoup companion `floor(w * 2^64 / q)` for a fixed
    /// operand `w < q`.
    #[inline]
    pub fn shoup(&self, w: u64) -> u64 {
        debug_assert!(w < self.q);
        (((w as u128) << 64) / self.q as u128) as u64
    }

    /// `a * w mod q` using the precomputed `w_shoup = self.shoup(w)`.
    /// Inputs in `[0, q)`; output in `[0, q)`.
    #[inline]
    pub fn mul_shoup(&self, a: u64, w: u64, w_shoup: u64) -> u64 {
        debug_assert!(a < self.q && w < self.q);
        let qhat = ((a as u128 * w_shoup as u128) >> 64) as u64;
        // a*w - qhat*q lies in [0, 2q); wrapping arithmetic is exact mod 2^64.
        let r = a.wrapping_mul(w).wrapping_sub(qhat.wrapping_mul(self.q));
        if r >= self.q {
            r - self.q
        } else {
            r
        }
    }

    /// `base^exp mod q` by square-and-multiply.
    pub fn pow(&self, mut base: u64, mut exp: u64) -> u64 {
        base = self.reduce_u64(base);
        let mut acc = 1 % self.q;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = self.mul(acc, base);
            }
            base = self.mul(base, base);
            exp >>= 1;
        }
        acc
    }

    /// Multiplicative inverse of `a` mod `q` (extended Euclid).
    /// Returns `None` if `gcd(a, q) != 1`.
    pub fn inv(&self, a: u64) -> Option<u64> {
        let (mut t, mut new_t) = (0i128, 1i128);
        let (mut r, mut new_r) = (self.q as i128, self.reduce_u64(a) as i128);
        while new_r != 0 {
            let quot = r / new_r;
            (t, new_t) = (new_t, t - quot * new_t);
            (r, new_r) = (new_r, r - quot * new_r);
        }
        if r != 1 {
            return None;
        }
        if t < 0 {
            t += self.q as i128;
        }
        Some(t as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SplitMix64;

    #[test]
    fn barrett_matches_u128_remainder() {
        let mut rng = SplitMix64::new(1);
        for &q in &[
            2u64,
            3,
            17,
            12289,
            (1 << 31) - 1,
            0x3fff_ffff_ffff_ffff, // 2^62 - 1
            0x2000_0000_0000_0001, // 2^61 + 1
        ] {
            let m = Modulus::new(q);
            for _ in 0..10_000 {
                let a = rng.next_u64() % q;
                let b = rng.next_u64() % q;
                assert_eq!(m.mul(a, b), ((a as u128 * b as u128) % q as u128) as u64);
                let w = rng.next_u64() % q;
                assert_eq!(m.mul_shoup(a, w, m.shoup(w)), m.mul(a, w));
            }
            // Extremes.
            assert_eq!(
                m.mul(q - 1, q - 1),
                (((q - 1) as u128).pow(2) % q as u128) as u64
            );
            assert_eq!(m.reduce_u64(u64::MAX), u64::MAX % q);
        }
    }

    #[test]
    fn add_sub_neg_inv_pow() {
        let m = Modulus::new(12289);
        assert_eq!(m.add(12288, 1), 0);
        assert_eq!(m.sub(0, 1), 12288);
        assert_eq!(m.neg(5), 12284);
        let x = m.inv(1234).unwrap();
        assert_eq!(m.mul(x, 1234), 1);
        assert_eq!(m.pow(3, 12288), 1); // Fermat
        assert!(Modulus::new(12).inv(4).is_none());
    }

    #[test]
    #[should_panic]
    fn rejects_too_large_modulus() {
        Modulus::new(1 << 62);
    }
}
