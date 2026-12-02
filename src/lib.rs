//! Toy BGV fully homomorphic encryption engine built on the number theoretic
//! transform (NTT).
//!
//! **Educational only. Not constant time, not audited, not secure.**
//!
//! Current scope (step 1): a CPU reference for
//! - word-sized modular arithmetic ([`modular`]),
//! - NTT-friendly prime generation ([`primes`]),
//! - forward/inverse negacyclic NTT over `Z_q[X]/(X^N + 1)` ([`ntt`]),
//! - an RNS basis of several primes ([`rns`]),
//! - a backend trait so a GPU implementation can be dropped in later
//!   and checked against the CPU one ([`backend`]).

// Index-based loops mirror the layout a GPU kernel will use, and `%` keeps
// the crate building on older toolchains than `is_multiple_of` needs.
#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]

pub mod backend;
pub mod modular;
pub mod ntt;
pub mod poly;
pub mod primes;
pub mod rns;
pub mod util;

pub use backend::{CpuBackend, NttBackend};
pub use modular::Modulus;
pub use ntt::NttTable;
pub use rns::RnsBasis;
