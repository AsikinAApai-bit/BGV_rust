//! Small helpers with no external dependencies.

/// SplitMix64 pseudo-random generator. **Not cryptographically secure**;
/// used only for deterministic tests and demos.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A vector of `n` values uniform-ish in `[0, q)` (modulo bias ignored).
    pub fn vec_mod(&mut self, n: usize, q: u64) -> Vec<u64> {
        (0..n).map(|_| self.next_u64() % q).collect()
    }
}

/// Reverses the lowest `bits` bits of `x`.
#[inline]
pub fn bit_reverse(x: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        x.reverse_bits() >> (usize::BITS - bits)
    }
}
