use super::*;

impl<const N: usize> GcmSiv<N>
where
  AesEncKey<N>: AesKey,
{
  /// Derive the per-nonce keys through the production dispatch, for diagnostic comparison.
  #[inline(always)]
  fn diag_derive_keys(&self, nonce: &Nonce96) -> ([u8; 16], <AesEncKey<N> as AesKey>::Bytes) {
    #[cfg(target_arch = "aarch64")]
    if let Some(master) = self.master_ek.aarch64_schedule() {
      let mut enc_key = <AesEncKey<N> as AesKey>::Bytes::default();
      // SAFETY: an AES-CE schedule shows that the CPU supports AES-CE. NEON is the AArch64 baseline.
      let auth_key = unsafe {
        let (auth_key, blocks) = crate::aead::aes::aarch64_gcmsiv_derive_keys(master, nonce.as_bytes());
        for (bytes, block) in enc_key.as_mut().as_chunks_mut::<16>().0.iter_mut().zip(blocks) {
          core::arch::aarch64::vst1q_u8(bytes.as_mut_ptr(), block);
        }
        auth_key.to_le_bytes()
      };
      return (auth_key, enc_key);
    }
    self.master_ek.gcmsiv_derive_keys(nonce.as_bytes())
  }
}

/// Encrypt one diagnostic tag block with a raw key.
#[inline(always)]
fn diag_raw_tag_aes<const N: usize>(enc_key: &<AesEncKey<N> as AesKey>::Bytes, block: &[u8; 16]) -> [u8; 16]
where
  AesEncKey<N>: AesKey,
{
  let mut out = *block;
  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  if crate::platform::caps().has(crate::platform::caps::s390x::MSA) {
    // SAFETY: the host supports the MSA AES instructions used with this raw key.
    unsafe { AesEncKey::<N>::s390x_encrypt_block_raw(enc_key, &mut out) };
    return out;
  }
  AesEncKey::<N>::expand(enc_key).encrypt_block(&mut out);
  out
}

/// Exercise counter-mode encryption with a raw key and fold the fixed diagnostic output to one
/// block.
#[inline(always)]
fn diag_ctr32<const N: usize>(
  enc_key: &<AesEncKey<N> as AesKey>::Bytes,
  tag: &[u8; 16],
  plaintext: &[u8; 44],
) -> [u8; 16]
where
  AesEncKey<N>: AesKey,
{
  let counter_block = counter_block(tag);
  let mut buffer = *plaintext;
  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  if crate::platform::caps().has(crate::platform::caps::s390x::MSA) {
    // SAFETY: the host supports the MSA AES instructions used by the production counter loop.
    unsafe { s390x_ctr32_le_xor_raw::<N>(enc_key, &counter_block, &mut buffer) };
    return crate::aead::ct_tests::fold16(&buffer);
  }
  AesEncKey::<N>::expand(enc_key).ctr32_encrypt(&counter_block, &mut buffer);
  crate::aead::ct_tests::fold16(&buffer)
}

/// Derive the AES-128-GCM-SIV per-nonce keys for diagnostic comparison.
#[must_use]
pub(crate) fn diag_aes128gcmsiv_derive_keys(cipher: &Aes128GcmSiv, nonce: &Nonce96) -> ([u8; 16], [u8; 16]) {
  cipher.inner.diag_derive_keys(nonce)
}

/// Derive the AES-256-GCM-SIV per-nonce keys for diagnostic comparison.
#[must_use]
pub(crate) fn diag_aes256gcmsiv_derive_keys(cipher: &Aes256GcmSiv, nonce: &Nonce96) -> ([u8; 16], [u8; 32]) {
  cipher.inner.diag_derive_keys(nonce)
}

/// Return the AES-GCM-SIV POLYVAL digest before nonce and AES tag finalization.
#[must_use]
pub(crate) fn diag_aes128gcmsiv_polyval_digest(auth_key: &[u8; 16], aad: &[u8], plaintext: &[u8]) -> [u8; 16] {
  let mut pv = polyval::Polyval::new(auth_key);
  pv.update_padded(aad);
  pv.update_padded(plaintext);
  let length_block = crate::aead::AeadByteLengths::from_usize(aad.len(), plaintext.len()).to_le_bits_block();
  pv.update_block(&length_block);
  pv.finalize()
}

/// Encrypt one diagnostic tag block with a raw AES-128 key.
#[must_use]
pub(crate) fn diag_aes128gcmsiv_raw_tag_aes(enc_key: &[u8; 16], block: &[u8; 16]) -> [u8; 16] {
  diag_raw_tag_aes::<11>(enc_key, block)
}

/// Encrypt one diagnostic tag block with a raw AES-256 key.
#[must_use]
pub(crate) fn diag_aes256gcmsiv_raw_tag_aes(enc_key: &[u8; 32], block: &[u8; 16]) -> [u8; 16] {
  diag_raw_tag_aes::<15>(enc_key, block)
}

/// Exercise AES-128 counter-mode encryption and fold the fixed diagnostic output to one block.
#[must_use]
pub(crate) fn diag_aes128gcmsiv_ctr32(enc_key: &[u8; 16], tag: &[u8; 16], plaintext: &[u8; 44]) -> [u8; 16] {
  diag_ctr32::<11>(enc_key, tag, plaintext)
}

/// Exercise AES-256 counter-mode encryption and fold the fixed diagnostic output to one block.
#[must_use]
pub(crate) fn diag_aes256gcmsiv_ctr32(enc_key: &[u8; 32], tag: &[u8; 16], plaintext: &[u8; 44]) -> [u8; 16] {
  diag_ctr32::<15>(enc_key, tag, plaintext)
}
