# BGV_rust

A toy BGV fully homomorphic encryption engine in Rust, built on the number
theoretic transform (NTT). Target runtime: Google Colab (GPU tier varies).

> Educational only. Not constant time, not audited, not secure.

## Status

| Step | What | State |
|------|------|-------|
| 1 | CPU reference: modular arithmetic, NTT primes, negacyclic NTT, RNS basis, tests | done |
| 2 | CUDA NTT (nvcc + FFI) behind `NttBackend`, checked bit-exact against CPU | next |
| 3 | BGV keygen / encrypt / decrypt / add / mul | later |
| 4 | Relinearisation, modulus switching (needs CRT / basis extension) | later |

## Layout

```
src/modular.rs   Modulus: add/sub/neg, Barrett mul (u128), Shoup mul, pow, inv
src/primes.rs    Miller–Rabin, NTT-friendly primes q ≡ 1 (mod 2N), 2N-th roots
src/ntt.rs       NttTable: forward (CT, natural -> bit-reversed), inverse (GS)
src/poly.rs      schoolbook negacyclic product (ground truth), NTT product
src/rns.rs       RnsBasis: one NttTable per prime, limb-major data layout
src/backend.rs   NttBackend trait + CpuBackend
tests/ntt.rs     round trip, naive evaluation, NTT vs schoolbook, RNS
colab/build_and_test.ipynb   install Rust, clone, test, demo on Colab
```

## Run

```sh
cargo test --release
cargo run --release --example ntt_demo
```

On Colab: open `colab/build_and_test.ipynb` (File > Open notebook > GitHub)
and run all cells.

## Design choices (assumptions, open to change)

These were picked as reasonable defaults, not derived from a security
analysis:

- **Moduli below 2^62.** Leaves headroom for lazy reduction later.
- **Barrett for general products, Shoup for twiddles.** Shoup needs only a
  64x64->128 high multiply, which maps well to CUDA (`__umul64hi`).
- **Forward output in bit-reversed order**, inverse takes bit-reversed
  input. Avoids explicit bit-reversal permutations; pointwise products do
  not care about order.
- **Canonical root**: the smallest primitive 2N-th root of unity, so CPU
  and GPU tables are identical by construction.
- **Limb-major RNS layout** (`data[l*N + i]`), one contiguous buffer per
  polynomial for single host-to-device copies.
- **Test sizes** N = 2 to 8192 with 17- to 62-bit primes; demo sizes
  N = 4096/8192/16384 with 60-bit primes. Real BGV parameters will be chosen
  in step 3.
- **No external crates** so Colab builds are quick and offline-friendly.
