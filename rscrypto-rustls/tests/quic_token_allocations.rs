//! An address-token seal and open allocate only their one-use AEAD keys.
//!
//! A QUIC endpoint issues and checks Retry and NEW_TOKEN tokens in its own
//! fixed buffers and charges every allocation to a budget. A counting
//! allocator, active on the test thread only, is the oracle. Constructing an
//! AES-256-GCM key allocates nothing with AES hardware and boxes the fallback
//! schedule without it, so the test measures one public construction first.
#![cfg(all(feature = "aes-gcm", feature = "hkdf"))]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use rscrypto::{Aes256Gcm, Aes256GcmKey};
use rscrypto_rustls::quic::AddressTokenKey;
use rustls::crypto::{GetRandomFailed, SecureRandom};

std::thread_local! {
  /// Allocations of this thread during a measurement; `None` outside one.
  static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record_allocation() {
  let _counter_result = ALLOCATIONS.try_with(|count| {
    if let Some(allocations) = count.get() {
      count.set(Some(allocations.strict_add(1)));
    }
  });
}

struct CountingAllocator;

// SAFETY: CountingAllocator preserves the global allocator contract because:
// 1. Every memory operation delegates to `System` with the original pointer and `Layout`.
// 2. Returned pointers and deallocations are exactly those that `System` produces and accepts.
// 3. The only added behavior is a thread-local counter update, which touches no allocation memory.
unsafe impl GlobalAlloc for CountingAllocator {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    record_allocation();
    // SAFETY: `layout` is forwarded unchanged to the system allocator.
    unsafe { System.alloc(layout) }
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    record_allocation();
    // SAFETY: `layout` is forwarded unchanged to the system allocator.
    unsafe { System.alloc_zeroed(layout) }
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    // SAFETY: `ptr` and `layout` came from the delegated system allocator.
    unsafe { System.dealloc(ptr, layout) }
  }

  unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    record_allocation();
    // SAFETY: The original pointer, layout, and requested size are forwarded unchanged.
    unsafe { System.realloc(ptr, layout, new_size) }
  }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Fixture entropy: every request is filled with one byte.
#[derive(Debug)]
struct Fixed(u8);

impl SecureRandom for Fixed {
  fn fill(&self, output: &mut [u8]) -> Result<(), GetRandomFailed> {
    output.fill(self.0);
    Ok(())
  }
}

/// Count the heap allocations of `operation` on this thread.
fn allocations(operation: impl FnOnce()) -> usize {
  ALLOCATIONS.with(|count| count.set(Some(0)));
  operation();
  ALLOCATIONS
    .with(|count| count.replace(None))
    .expect("an active measurement")
}

#[test]
fn address_token_seal_and_open_allocate_only_their_aead_keys() {
  const AAD: &[u8] = b"retry 192.0.2.7:50000";
  let key = AddressTokenKey::generate(&Fixed(0x42)).expect("token key");
  let mut token = [0x5a; 64 + AddressTokenKey::OVERHEAD];

  // The first construction also caches the CPU capabilities.
  let aead_key = Aes256GcmKey::generate(|out| out.fill(0x24));
  drop(Aes256Gcm::new(&aead_key));
  let per_key = allocations(|| drop(Aes256Gcm::new(&aead_key)));

  let mut opened = None;
  let token_allocations = allocations(|| {
    let sealed = key.seal(&Fixed(0x13), &mut token, AAD);
    opened = Some(sealed.and_then(|()| key.open(&mut token, AAD).map(|plaintext| plaintext.len())));
  });

  assert_eq!(opened.expect("measured").expect("seal and open"), 64);
  assert_eq!(
    token_allocations,
    per_key.strict_mul(2),
    "an address-token seal and open allocate only their AES-256-GCM keys"
  );
}
