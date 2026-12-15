//! Optimized cleanup sentinel for the production fixed-size secret owner.

/// Consume a production owner without observing its storage after destruction.
///
/// The returned byte keeps initialization live. No read after drop can hide a missing cleanup barrier.
/// This check covers only this owner and alignment.
#[unsafe(no_mangle)]
#[inline(never)]
pub(crate) fn zeroize_entry_secret_bytes_32(input: &[u8; 32]) -> u8 {
  // A fixed alignment keeps the sentinel straight-line and reviewable. The
  // production destructor still owns every write; unaligned paths are outside
  // this sentinel's scope.
  #[repr(align(8))]
  struct Aligned(rscrypto::SecretBytes<32>);
  let secret = Aligned(rscrypto::SecretBytes::new(*input));
  core::hint::black_box(&secret).0.as_bytes()[0]
}
