//! NTT-friendly prime generation.
//!
//! A negacyclic NTT of length `N` over `Z_q` needs a primitive `2N`-th root
//! of unity `psi`, which exists iff `q ≡ 1 (mod 2N)` for prime `q`.

use crate::modular::{Modulus, MAX_MODULUS_BITS};

/// Deterministic Miller–Rabin for all `u64` inputs.
///
/// Uses the first twelve primes as witnesses (2..=37), which is a known
/// deterministic witness set for every 64-bit integer.
pub fn is_prime(n: u64) -> bool {
    const WITNESSES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for &p in &WITNESSES {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    let mulmod = |a: u64, b: u64| ((a as u128 * b as u128) % n as u128) as u64;
    let powmod = |mut b: u64, mut e: u64| {
        let mut acc = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                acc = mulmod(acc, b);
            }
            b = mulmod(b, b);
            e >>= 1;
        }
        acc
    };
    'witness: for &a in &WITNESSES {
        let mut x = powmod(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mulmod(x, x);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// Returns `count` distinct primes `q` with exactly `bits` bits and
/// `q ≡ 1 (mod 2n)`, in descending order starting just below `2^bits`.
///
/// Panics if `n` is not a power of two, if `bits` is out of range, or if
/// not enough such primes exist in `[2^(bits-1), 2^bits)`.
pub fn ntt_primes(bits: u32, n: usize, count: usize) -> Vec<u64> {
    assert!(n.is_power_of_two(), "n must be a power of two");
    assert!(
        (2..=MAX_MODULUS_BITS).contains(&bits),
        "bits must be in 2..={MAX_MODULUS_BITS}"
    );
    let step = 2 * n as u64;
    let lower = 1u64 << (bits - 1);
    // Largest candidate below 2^bits that is ≡ 1 (mod 2n).
    let top = (1u64 << bits) - 1;
    let mut cand = top - ((top - 1) % step);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        assert!(
            cand > lower && cand > step,
            "not enough {bits}-bit primes ≡ 1 mod {step}"
        );
        if is_prime(cand) {
            out.push(cand);
        }
        cand -= step;
    }
    out
}

/// Finds a primitive `order`-th root of unity mod prime `q`, where `order`
/// is a power of two dividing `q - 1`.
///
/// Deterministic: tries `x = 2, 3, ...` and returns the first
/// `x^((q-1)/order)` whose `order/2`-th power is `-1` (which, for a
/// power-of-two order, is equivalent to having exact order `order`).
/// Then picks the smallest root among all primitive roots `psi^(odd)` so
/// the choice is canonical and reproducible across backends.
pub fn primitive_root_of_unity(order: u64, q: u64) -> u64 {
    assert!(order.is_power_of_two() && order >= 2);
    assert!((q - 1) % order == 0, "order must divide q - 1");
    let m = Modulus::new(q);
    let cofactor = (q - 1) / order;
    for x in 2..q {
        let psi = m.pow(x, cofactor);
        if m.pow(psi, order / 2) == q - 1 {
            // Canonical choice: smallest primitive root among psi^k, k odd.
            let psi2 = m.mul(psi, psi);
            let mut best = psi;
            let mut cur = psi;
            for _ in 1..order / 2 {
                cur = m.mul(cur, psi2);
                best = best.min(cur);
            }
            return best;
        }
    }
    unreachable!("q is not prime or order does not divide q - 1");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_primes() {
        let ps: Vec<u64> = (0..50).filter(|&x| is_prime(x)).collect();
        assert_eq!(
            ps,
            vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
        );
        assert!(is_prime(12289));
        assert!(is_prime((1 << 61) - 1)); // Mersenne prime M61
        assert!(!is_prime(3_215_031_751)); // strong pseudoprime to bases 2,3,5,7
        assert!(!is_prime((1 << 62) - 1));
    }

    #[test]
    fn generated_primes_are_ntt_friendly() {
        for &(bits, n) in &[(30u32, 1024usize), (50, 4096), (60, 8192), (62, 16)] {
            let ps = ntt_primes(bits, n, 3);
            assert_eq!(ps.len(), 3);
            for w in ps.windows(2) {
                assert!(w[0] > w[1]);
            }
            for &q in &ps {
                assert!(is_prime(q));
                assert_eq!(64 - q.leading_zeros(), bits);
                assert_eq!(q % (2 * n as u64), 1);
            }
        }
    }

    #[test]
    fn root_has_exact_order() {
        let n = 1024u64;
        let q = ntt_primes(40, n as usize, 1)[0];
        let m = Modulus::new(q);
        let psi = primitive_root_of_unity(2 * n, q);
        assert_eq!(m.pow(psi, 2 * n), 1);
        assert_eq!(m.pow(psi, n), q - 1);
        // Small textbook case: q = 17, 8th roots of unity.
        let r = primitive_root_of_unity(8, 17);
        let m17 = Modulus::new(17);
        assert_eq!(m17.pow(r, 4), 16);
    }
}
