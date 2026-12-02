#![allow(clippy::needless_range_loop)]

use bgv::poly::{negacyclic_mul_ntt, negacyclic_mul_schoolbook};
use bgv::primes::ntt_primes;
use bgv::util::{bit_reverse, SplitMix64};
use bgv::{CpuBackend, NttBackend, NttTable, RnsBasis};

/// (N, prime bit size) pairs exercised by the tests. Chosen to cover tiny
/// rings, typical BGV sizes, and moduli at the 62-bit limit.
const CASES: &[(usize, u32)] = &[
    (2, 17),
    (8, 20),
    (64, 30),
    (256, 45),
    (1024, 50),
    (4096, 60),
    (8192, 62),
];

#[test]
fn round_trip_is_identity() {
    let mut rng = SplitMix64::new(42);
    for &(n, bits) in CASES {
        for q in ntt_primes(bits, n, 2) {
            let t = NttTable::new(n, q);
            for _ in 0..3 {
                let a = rng.vec_mod(n, q);
                let mut b = a.clone();
                t.forward(&mut b);
                t.inverse(&mut b);
                assert_eq!(a, b, "round trip failed for n={n}, q={q}");
            }
        }
    }
}

#[test]
fn forward_matches_naive_evaluation() {
    // Slot i must equal a(psi^(2*bitrev(i)+1)).
    let mut rng = SplitMix64::new(7);
    for &(n, bits) in &[(8usize, 20u32), (64, 40), (256, 61)] {
        let q = ntt_primes(bits, n, 1)[0];
        let t = NttTable::new(n, q);
        let m = *t.modulus();
        let a = rng.vec_mod(n, q);
        let mut fa = a.clone();
        t.forward(&mut fa);
        for i in 0..n {
            let x = m.pow(t.psi(), 2 * bit_reverse(i, t.log_n()) as u64 + 1);
            // Horner evaluation.
            let y = a.iter().rev().fold(0u64, |acc, &c| m.add(m.mul(acc, x), c));
            assert_eq!(fa[i], y, "slot {i} mismatch (n={n}, q={q})");
        }
    }
}

#[test]
fn ntt_multiplication_matches_schoolbook() {
    let mut rng = SplitMix64::new(2026);
    for &(n, bits) in CASES.iter().filter(|c| c.0 <= 1024) {
        for q in ntt_primes(bits, n, 2) {
            let t = NttTable::new(n, q);
            for _ in 0..3 {
                let a = rng.vec_mod(n, q);
                let b = rng.vec_mod(n, q);
                assert_eq!(
                    negacyclic_mul_ntt(&a, &b, &t),
                    negacyclic_mul_schoolbook(&a, &b, t.modulus()),
                    "mismatch for n={n}, q={q}"
                );
            }
        }
    }
}

#[test]
fn negacyclic_wraparound() {
    // X^(N-1) * X = X^N = -1 in Z_q[X]/(X^N+1).
    let n = 16;
    let q = ntt_primes(30, n, 1)[0];
    let t = NttTable::new(n, q);
    let mut a = vec![0u64; n];
    let mut b = vec![0u64; n];
    a[n - 1] = 1;
    b[1] = 1;
    let c = negacyclic_mul_ntt(&a, &b, &t);
    let mut expected = vec![0u64; n];
    expected[0] = q - 1;
    assert_eq!(c, expected);
}

#[test]
fn linearity() {
    let mut rng = SplitMix64::new(3);
    let n = 512;
    let q = ntt_primes(55, n, 1)[0];
    let t = NttTable::new(n, q);
    let m = *t.modulus();
    let a = rng.vec_mod(n, q);
    let b = rng.vec_mod(n, q);
    let sum: Vec<u64> = a.iter().zip(&b).map(|(&x, &y)| m.add(x, y)).collect();
    let (mut fa, mut fb, mut fs) = (a, b, sum);
    t.forward(&mut fa);
    t.forward(&mut fb);
    t.forward(&mut fs);
    for i in 0..n {
        assert_eq!(fs[i], m.add(fa[i], fb[i]));
    }
}

#[test]
fn rns_backend_round_trip_and_mul() {
    let mut rng = SplitMix64::new(99);
    let n = 256;
    let basis = RnsBasis::generate(n, 50, 3);
    let primes = basis.primes();
    assert_eq!(primes.len(), 3);
    let backend = CpuBackend;

    let a: Vec<u64> = primes.iter().flat_map(|&q| rng.vec_mod(n, q)).collect();
    let b: Vec<u64> = primes.iter().flat_map(|&q| rng.vec_mod(n, q)).collect();

    let mut x = a.clone();
    backend.forward_rns(&basis, &mut x);
    backend.inverse_rns(&basis, &mut x);
    assert_eq!(x, a);

    let (mut fa, mut fb) = (a.clone(), b.clone());
    backend.forward_rns(&basis, &mut fa);
    backend.forward_rns(&basis, &mut fb);
    let mut fc = vec![0u64; fa.len()];
    for (l, t) in basis.tables().iter().enumerate() {
        let m = t.modulus();
        for i in l * n..(l + 1) * n {
            fc[i] = m.mul(fa[i], fb[i]);
        }
    }
    backend.inverse_rns(&basis, &mut fc);
    for (l, t) in basis.tables().iter().enumerate() {
        let r = l * n..(l + 1) * n;
        assert_eq!(
            fc[r.clone()],
            negacyclic_mul_schoolbook(&a[r.clone()], &b[r], t.modulus())[..]
        );
    }
}
