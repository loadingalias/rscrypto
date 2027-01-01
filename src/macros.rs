macro_rules! define_unit_error {
  (
    $(#[$meta:meta])*
    pub struct $name:ident;
    $display:literal
  ) => {
    $(#[$meta])*
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct $name;

    impl $name {
      /// Construct this error value.
      #[inline]
      #[must_use]
      pub const fn new() -> Self {
        Self
      }
    }

    impl Default for $name {
      #[inline]
      fn default() -> Self {
        Self::new()
      }
    }

    impl core::fmt::Display for $name {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str($display)
      }
    }

    impl core::error::Error for $name {}
  };
}

#[cfg(any(
  feature = "crc16",
  feature = "crc24",
  feature = "crc32",
  feature = "crc64",
  feature = "adler32"
))]
macro_rules! impl_std_io_write_for_checksum {
  ($type:ty) => {
    #[cfg(feature = "std")]
    impl std::io::Write for $type {
      #[inline]
      fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        <Self as crate::traits::Checksum>::update(self, buf);
        Ok(buf.len())
      }

      #[inline]
      fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
      }

      #[inline]
      fn write_vectored(&mut self, bufs: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
        let mut written = 0usize;
        for buf in bufs {
          written = written.saturating_add(buf.len());
        }
        for buf in bufs {
          <Self as crate::traits::Checksum>::update(self, buf.as_ref());
        }
        Ok(written)
      }
    }
  };
}

#[cfg(any(
  feature = "sha2",
  feature = "sha3",
  feature = "blake2b",
  feature = "blake2s",
  feature = "blake3",
  feature = "ascon-hash"
))]
macro_rules! impl_std_io_write_for_digest {
  ($type:ty) => {
    #[cfg(feature = "std")]
    impl std::io::Write for $type {
      #[inline]
      fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        <Self as crate::traits::Digest>::update(self, buf);
        Ok(buf.len())
      }

      #[inline]
      fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
      }

      #[inline]
      fn write_vectored(&mut self, bufs: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
        let mut written = 0usize;
        for buf in bufs {
          written = written.saturating_add(buf.len());
        }
        for buf in bufs {
          <Self as crate::traits::Digest>::update(self, buf.as_ref());
        }
        Ok(written)
      }
    }
  };
}

#[cfg(all(
  any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "sse2")),
  any(feature = "chacha20poly1305", feature = "xchacha20poly1305")
))]
macro_rules! define_target_feature_forwarder {
  (
    pub(super) fn $name:ident($($arg:ident : $arg_ty:ty),* $(,)?) $(-> $ret:ty)? {
      feature = $feature:literal;
      outer_safety = $outer_safety:literal;
      inner_safety = $inner_safety:literal;
      call = $call:expr;
    }
  ) => {
    #[inline]
    pub(super) fn $name($($arg : $arg_ty),*) $(-> $ret)? {
      // SAFETY: $outer_safety
      unsafe { __target_feature_forwarder_impl($($arg),*) }
    }

    #[target_feature(enable = $feature)]
    #[doc = concat!("Forward through the `", $feature, "` target-feature boundary.")]
    ///
    /// # Safety
    ///
    /// The current CPU must support the named target feature. The safe outer wrapper may call this function only after
    /// its dispatch invariant has established that capability.
    unsafe fn __target_feature_forwarder_impl($($arg : $arg_ty),*) $(-> $ret)? {
      // SAFETY: $inner_safety
      unsafe { $call }
    }
  };
}

#[cfg(feature = "sha2")]
macro_rules! define_sha_family_dispatch {
  (
    kernel_id: $kernel_id:ty,
    compress_fn_ty: $compress_fn_ty:ty,
    portable_kernel: $portable_kernel:path,
    compress_fn: $compress_fn:path,
    required_caps: $required_caps:path,
    runtime_kernel: $runtime_kernel:path,
    compile_time: {
      hw: $compile_time_hw:expr,
      name: $compile_time_name:expr,
      best: $compile_time_best:expr,
    },
  ) => {
    #[derive(Clone, Copy)]
    struct Entry {
      compress_blocks: $compress_fn_ty,
      name: &'static str,
    }

    static ACTIVE: crate::backend::cache::OnceCache<Entry> = crate::backend::cache::OnceCache::new();

    #[inline]
    #[must_use]
    fn resolve(id: $kernel_id, caps: crate::platform::Caps) -> $kernel_id {
      if caps.has($required_caps(id)) {
        id
      } else {
        $portable_kernel
      }
    }

    #[inline]
    #[must_use]
    fn active() -> Entry {
      ACTIVE.get_or_init(|| {
        let caps = crate::platform::caps();
        let id = resolve($runtime_kernel(caps), caps);
        Entry {
          compress_blocks: $compress_fn(id),
          name: id.as_str(),
        }
      })
    }

    #[inline]
    #[must_use]
    pub(crate) fn kernel_name_for_len(_len: usize) -> &'static str {
      if $compile_time_hw {
        return $compile_time_name;
      }
      active().name
    }

    #[inline]
    #[must_use]
    pub(crate) fn compress_dispatch() -> $compress_fn_ty {
      if $compile_time_hw {
        return $compile_time_best;
      }
      active().compress_blocks
    }
  };
}

#[cfg(feature = "sha2")]
macro_rules! define_sha_digest {
  (
    compress_fn_ty: $compress_fn_ty:ty,
    output_len: $output_len:expr,
    word: $word:ty,
    total_bits_ty: $total_bits_ty:ty,
    length_offset: $length_offset:expr,
    h0: $h0:path,
  ) => {
    #[inline]
    #[must_use]
    pub(crate) fn digest(data: &[u8]) -> [u8; $output_len] {
      digest_oneshot(data, compress_dispatch())
    }

    /// The one-shot digest of `.0`.
    struct OneShot<'a>(&'a [u8]);

    impl crate::hashes::crypto::WithCompress<[$word; 8]> for OneShot<'_> {
      type Output = [u8; $output_len];

      #[inline(always)]
      fn run(self, compress: impl Fn(&mut [$word; 8], &[u8])) -> [u8; $output_len] {
        let data = self.0;
        let mut state = $h0;

        let (blocks, rest) = data.as_chunks::<BLOCK_LEN>();
        if !blocks.is_empty() {
          compress(&mut state, &data[..blocks.len().strict_mul(BLOCK_LEN)]);
        }

        let total_bits = (data.len() as $total_bits_ty).strict_mul(8);

        let mut block = [0u8; BLOCK_LEN];
        // The copy of no bytes is a slow call on some systems.
        if !rest.is_empty() {
          block[..rest.len()].copy_from_slice(rest);
        }
        block[rest.len()] = 0x80;

        if rest.len() >= $length_offset {
          compress(&mut state, &block);
          block = [0u8; BLOCK_LEN];
        }

        block[$length_offset..BLOCK_LEN].copy_from_slice(&total_bits.to_be_bytes());
        compress(&mut state, &block);

        let mut out = [0u8; $output_len];
        crate::hashes::crypto::Sha2Word::write_digest(&state, &mut out);
        out
      }
    }

    /// Select the kernel once, so each compression of the digest is one
    /// direct call.
    #[inline]
    pub(super) fn digest_oneshot(data: &[u8], compress_blocks: $compress_fn_ty) -> [u8; $output_len] {
      compress_blocks.with(OneShot(data))
    }
  };
}

/// Define the operations of a SHA-2 state that hashes secret input.
///
/// The constructors take the kernel, so no later operation reaches capability detection. Each
/// operation works in place: the state owns every copy of a secret word that this code makes, and it
/// clears them on drop. The kernel can still spill secret words, so the caller ends each of its own
/// operations with one `scrub` of that kernel.
#[cfg(any(feature = "hmac", feature = "ed25519", feature = "rsa"))]
macro_rules! impl_sha2_secret {
  ($base:ident, $word:ty, $length:ty, $kernel:ty, $digest_len:literal, |$state:ident| $selected:expr) => {
    /// An empty state that hashes with `kernel`.
    #[inline]
    pub(crate) fn with_kernel(kernel: $kernel) -> Self {
      Self {
        state: H0,
        block: [0; BLOCK_LEN],
        block_len: 0,
        bytes_hashed: 0,
        compress_blocks: kernel,
        dispatch_initialized: true,
      }
    }

    /// The kernel of this state.
    #[inline(always)]
    pub(crate) fn selected_kernel(&self) -> $kernel {
      let $state = self;
      $selected
    }

    /// Absorb `data`, and return whether that ran the kernel.
    #[inline]
    pub(crate) fn absorb(&mut self, data: &[u8]) -> bool {
      let (kernel, hashed) = (self.selected_kernel(), self.bytes_hashed);
      self.update_with(data, kernel);
      self.bytes_hashed != hashed
    }

    /// Overwrite what the kernel left on the stack below the caller's frame.
    #[inline(always)]
    #[cfg(feature = "hmac")]
    pub(crate) fn scrub(&self) {
      self.selected_kernel().scrub();
    }

    /// Write the digest to `output`. The state is spent.
    #[inline]
    pub(crate) fn finish(&mut self, output: &mut [u8; $digest_len]) {
      let kernel = self.selected_kernel();
      let total_len = self.bytes_hashed.strict_add(self.block_len as $length);
      $base::finalize_state_words_in_place(&mut self.state, &mut self.block, self.block_len, total_len, kernel);
      crate::hashes::crypto::Sha2Word::write_digest(&self.state, output);
    }

    /// Write the digest of `data` to `output`. Inline, so that the scrub of the caller covers the kernel.
    #[inline(always)]
    pub(crate) fn digest_secret(kernel: $kernel, data: &[u8], output: &mut [u8; $digest_len]) {
      let mut hash = Self::with_kernel(kernel);
      hash.absorb(data);
      hash.finish(output);
    }

    /// Write `key` to the zero-filled `block`. HMAC replaces a key that is longer than a block with
    /// its digest.
    #[inline(always)]
    #[cfg(feature = "hmac")]
    pub(crate) fn load_hmac_key(kernel: $kernel, key: &[u8], block: &mut [u8; BLOCK_LEN]) {
      if key.len() > BLOCK_LEN {
        Self::digest_secret(kernel, key, &mut block.as_chunks_mut::<$digest_len>().0[0]);
      } else if !key.is_empty() {
        block[..key.len()].copy_from_slice(key);
      }
    }

    /// The state after one HMAC pad block, which left `init`.
    #[inline]
    #[cfg(feature = "hmac")]
    pub(crate) fn after_pad(kernel: $kernel, init: &[$word; 8]) -> Self {
      Self {
        state: *init,
        block: [0; BLOCK_LEN],
        block_len: 0,
        bytes_hashed: BLOCK_LEN as $length,
        compress_blocks: kernel,
        dispatch_initialized: true,
      }
    }

    /// Become the state after one HMAC pad block, which left `init`.
    #[inline]
    #[cfg(feature = "hmac")]
    pub(crate) fn restart(&mut self, init: &[$word; 8]) {
      self.state = *init;
      crate::traits::ct::zeroize(&mut self.block);
      self.block_len = 0;
      self.bytes_hashed = BLOCK_LEN as $length;
    }

    /// Write the HMAC tag of this inner hash to `output`. `outer_init` is the state after the outer
    /// pad. The state is spent until [`restart`](Self::restart).
    #[inline]
    #[cfg(feature = "hmac")]
    pub(crate) fn finish_hmac(&mut self, outer_init: &[$word; 8], output: &mut [u8; $digest_len]) {
      let kernel = self.selected_kernel();
      let total_len = self.bytes_hashed.strict_add(self.block_len as $length);
      $base::finalize_state_words_in_place(&mut self.state, &mut self.block, self.block_len, total_len, kernel);
      crate::hashes::crypto::Sha2Word::write_digest::<$digest_len>(
        &self.state,
        &mut self.block.as_chunks_mut::<$digest_len>().0[0],
      );
      self.state = *outer_init;
      let total_len = const { (BLOCK_LEN + $digest_len) as $length };
      $base::finalize_state_words_in_place(&mut self.state, &mut self.block, $digest_len, total_len, kernel);
      crate::hashes::crypto::Sha2Word::write_digest(&self.state, output);
    }
  };
}

#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "chacha20poly1305",
  feature = "xchacha20poly1305",
  feature = "aegis256",
  feature = "ascon-aead"
))]
macro_rules! define_aead_key_type {
  ($name:ident, $len:expr, $doc:literal) => {
    #[doc = $doc]
    pub struct $name([u8; Self::LENGTH]);

    impl $name {
      /// Key length in bytes.
      pub const LENGTH: usize = $len;

      /// Compare two keys without exposing a branchable boolean.
      #[inline]
      pub fn ct_eq(&self, other: &Self) -> crate::traits::ct::CtDecision {
        crate::traits::ct::fixed_eq(&self.0, &other.0)
      }

      /// Construct a typed key from raw bytes.
      #[inline]
      #[must_use]
      pub const fn from_bytes(bytes: [u8; Self::LENGTH]) -> Self {
        Self(bytes)
      }

      /// Explicitly extract the key bytes into a zeroizing wrapper.
      #[inline]
      #[must_use]
      pub fn expose_secret(&self) -> crate::SecretBytes<{ Self::LENGTH }> {
        crate::SecretBytes::new(self.0)
      }

      /// Explicitly duplicate this secret key.
      #[inline]
      #[must_use]
      pub const fn duplicate_secret(&self) -> Self {
        Self(self.0)
      }

      /// Borrow the key bytes.
      #[inline]
      #[must_use]
      pub const fn as_bytes(&self) -> &[u8; Self::LENGTH] {
        &self.0
      }
    }

    impl AsRef<[u8]> for $name {
      #[inline]
      fn as_ref(&self) -> &[u8] {
        &self.0
      }
    }

    impl core::fmt::Debug for $name {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}(****)", stringify!($name))
      }
    }

    impl $name {
      #[doc = concat!(
                                                    "Construct a key by filling bytes from the provided closure.\n\n",
                                                    "```rust\n",
                                                    "# use rscrypto::",
                                                    stringify!($name),
                                                    ";\n",
                                                    "let key = ",
                                                    stringify!($name),
                                                    "::generate(|buf| buf.fill(0xA5));\n",
                                                    "assert_eq!(key.as_bytes(), &[0xA5; ",
                                                    stringify!($name),
                                                    "::LENGTH]);\n",
                                                    "```"
                                                  )]
      #[inline]
      #[must_use]
      pub fn generate(fill: impl FnOnce(&mut [u8; Self::LENGTH])) -> Self {
        let mut bytes = crate::secret::ZeroizingBytes::<{ Self::LENGTH }>::zeroed();
        fill(bytes.as_mut_array());
        Self(*bytes.as_array())
      }

      impl_try_random!();
    }

    impl_hex_fmt_secret!($name);
    impl_serde_secret_bytes!($name);

    impl Drop for $name {
      #[inline]
      fn drop(&mut self) {
        crate::traits::ct::zeroize(&mut self.0);
      }
    }
  };
}

#[cfg(any(
  feature = "aes-gcm",
  feature = "aes-gcm-siv",
  feature = "aes-siv",
  feature = "chacha20poly1305",
  feature = "xchacha20poly1305",
  feature = "aegis256",
  feature = "ascon-aead"
))]
macro_rules! define_aead_tag_type {
  ($name:ident, $len:expr, $doc:literal) => {
    #[doc = $doc]
    #[derive(Clone, Copy)]
    pub struct $name([u8; Self::LENGTH]);

    impl core::hash::Hash for $name {
      #[inline]
      fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        core::hash::Hash::hash(&self.0, state);
      }
    }

    impl $name {
      /// Tag length in bytes.
      pub const LENGTH: usize = $len;

      /// Compare two tags without exposing a branchable boolean.
      #[inline]
      pub fn ct_eq(&self, other: &Self) -> crate::traits::ct::CtDecision {
        crate::traits::ct::fixed_eq(&self.0, &other.0)
      }

      /// Construct a typed tag from raw bytes.
      #[inline]
      #[must_use]
      pub const fn from_bytes(bytes: [u8; Self::LENGTH]) -> Self {
        Self(bytes)
      }

      /// Return the tag bytes.
      #[inline]
      #[must_use]
      pub const fn to_bytes(self) -> [u8; Self::LENGTH] {
        self.0
      }

      /// Borrow the tag bytes.
      #[inline]
      #[must_use]
      pub const fn as_bytes(&self) -> &[u8; Self::LENGTH] {
        &self.0
      }
    }

    impl Default for $name {
      #[inline]
      fn default() -> Self {
        Self([0u8; Self::LENGTH])
      }
    }

    impl AsRef<[u8]> for $name {
      #[inline]
      fn as_ref(&self) -> &[u8] {
        &self.0
      }
    }

    impl core::fmt::Debug for $name {
      fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}(", stringify!($name))?;
        crate::hex::fmt_hex_lower(&self.0, f)?;
        write!(f, ")")
      }
    }

    impl_hex_fmt!($name);
    impl_serde_bytes!($name);
  };
}
