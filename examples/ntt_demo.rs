//! Prints parameters and rough CPU timings for the reference NTT.
//! Run with: cargo run --release --example ntt_demo

use bgv::poly::{negacyclic_mul_ntt, negacyclic_mul_schoolbook};
use bgv::util::SplitMix64;
use bgv::{CpuBackend, NttBackend, RnsBasis};
use std::time::Instant;

fn main() {
    let mut rng = SplitMix64::new(1);
    let backend = CpuBackend;
    println!("backend: {}", backend.name());

    for &(n, bits, limbs) in &[(4096usize, 60u32, 2usize), (8192, 60, 4), (16384, 60, 8)] {
        let basis = RnsBasis::generate(n, bits, limbs);
        let mut data: Vec<u64> = basis
            .primes()
            .iter()
            .flat_map(|&q| rng.vec_mod(n, q))
            .collect();
        let orig = data.clone();
        let reps = 20;
        let t0 = Instant::now();
        for _ in 0..reps {
            backend.forward_rns(&basis, &mut data);
            backend.inverse_rns(&basis, &mut data);
        }
        let per = t0.elapsed() / (2 * reps);
        assert_eq!(data, orig);
        println!("N={n:6} limbs={limbs} ({bits}-bit primes): {per:?} per {limbs}-limb transform");
    }

    // Sanity check against schoolbook at a small size.
    let basis = RnsBasis::generate(512, 50, 1);
    let t = &basis.tables()[0];
    let q = t.modulus().value();
    let a = rng.vec_mod(512, q);
    let b = rng.vec_mod(512, q);
    assert_eq!(
        negacyclic_mul_ntt(&a, &b, t),
        negacyclic_mul_schoolbook(&a, &b, t.modulus())
    );
    println!("NTT product matches schoolbook at N=512, q={q}");
}
