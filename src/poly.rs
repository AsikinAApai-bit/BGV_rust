//! Reference polynomial operations in `Z_q[X]/(X^N + 1)`.

use crate::modular::Modulus;
use crate::ntt::NttTable;

/// Schoolbook negacyclic product, `O(N^2)`. The ground truth for tests.
pub fn negacyclic_mul_schoolbook(a: &[u64], b: &[u64], m: &Modulus) -> Vec<u64> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut c = vec![0u64; n];
    for i in 0..n {
        for j in 0..n {
            let p = m.mul(a[i], b[j]);
            let k = i + j;
            if k < n {
                c[k] = m.add(c[k], p);
            } else {
                // X^N = -1
                c[k - n] = m.sub(c[k - n], p);
            }
        }
    }
    c
}

/// Pointwise product `c[i] = a[i] * b[i] mod q` (for NTT-domain values).
pub fn pointwise_mul(a: &[u64], b: &[u64], m: &Modulus) -> Vec<u64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| m.mul(x, y)).collect()
}

/// Negacyclic product via forward NTT, pointwise product, inverse NTT.
pub fn negacyclic_mul_ntt(a: &[u64], b: &[u64], table: &NttTable) -> Vec<u64> {
    let mut fa = a.to_vec();
    let mut fb = b.to_vec();
    table.forward(&mut fa);
    table.forward(&mut fb);
    let mut c = pointwise_mul(&fa, &fb, table.modulus());
    table.inverse(&mut c);
    c
}
