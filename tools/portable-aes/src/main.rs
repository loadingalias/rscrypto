//! Portable AES baseline: key setup, single-block latency, bulk throughput, and stack use.
//!
//! `scripts/bench/portable_aes.py` runs this program under Wasmtime for `wasm32-wasip1`, and
//! natively, where `portable-only` stands for a CPU without AES instructions. For AES-128 and
//! AES-256, each sample times a fixed number of production calls of one operation: QUIC
//! header-protection key setup (one AES key expansion), one header-protection mask (one AES block),
//! and AES-GCM sealing of 16 KiB in place (AES-CTR and GHASH). On wasm32 the program also reports
//! the deepest shadow-stack use of one call of each operation, in bytes below the measuring frame;
//! 256 bytes is the floor of a call that stays in Wasm locals.

use core::hint::black_box;
use std::time::Instant;

use rscrypto::aead::expert::header_protection::{
  Aes128HeaderProtection, Aes128HeaderProtectionKey, Aes256HeaderProtection, Aes256HeaderProtectionKey,
};
use rscrypto::aead::{Nonce96, expert::AeadWithNonce as _};
use rscrypto::{Aes128Gcm, Aes128GcmKey, Aes256Gcm, Aes256GcmKey};

/// Samples of each operation; the summary takes their minimum and median.
const SAMPLES: usize = 31;
/// Bytes that one bulk call seals.
const BULK: usize = 16 * 1024;

/// One operation: its name, the calls in each sample, and the work of one call.
struct Operation<'a> {
  name: &'static str,
  calls: u32,
  run: Box<dyn FnMut() + 'a>,
}

/// Nanoseconds per call in each sample, after one warm-up sample.
fn time(operation: &mut Operation<'_>) -> Vec<u64> {
  let mut sample = || {
    let start = Instant::now();
    for _ in 0..operation.calls {
      (operation.run)();
    }
    u64::try_from(start.elapsed().as_nanos())
      .expect("sample time fits u64")
      .strict_div(u64::from(operation.calls))
  };
  sample();
  let mut nanos: Vec<u64> = (0..SAMPLES).map(|_| sample()).collect();
  nanos.sort_unstable();
  nanos
}

#[cfg(target_arch = "wasm32")]
mod stack {
  use core::hint::black_box;

  /// Bytes painted below the measuring frame, a part of the 1 MiB wasm32-wasip1 shadow stack.
  const DEPTH: usize = 128 * 1024;
  /// Bytes left unpainted below the measuring marker, more than the measuring frame holds. A call
  /// that changes no painted byte reports this floor.
  const GAP: usize = 256;
  const PAINT: u8 = 0xa5;

  /// The deepest shadow-stack use of one call of `run`, in bytes below this frame's marker.
  #[inline(never)]
  pub fn high_water(run: &mut dyn FnMut()) -> usize {
    let marker = 0u8;
    let top = core::ptr::from_ref(black_box(&marker)).addr();
    let base = top
      .checked_sub(DEPTH)
      .expect("the shadow stack holds the painted region");
    // SAFETY: wasm32 has one thread, and the shadow stack grows down in linear memory. Below this
    // frame, which `GAP` covers, the stack region holds no live frame until `run` is called, so the
    // painted bytes belong to no object.
    unsafe {
      core::ptr::write_bytes(
        core::ptr::with_exposed_provenance_mut::<u8>(base),
        PAINT,
        DEPTH.strict_sub(GAP),
      )
    };
    run();
    let lowest = (base..top)
      // SAFETY: every address lies in the painted part of linear memory, which stays mapped.
      .find(|&address| unsafe { core::ptr::read_volatile(core::ptr::with_exposed_provenance::<u8>(address)) } != PAINT)
      .unwrap_or(top);
    assert!(lowest > base, "the call used the whole painted region");
    top.strict_sub(lowest)
  }
}

fn main() {
  let sample = [0x5a; 16];
  let hp128 = Aes128HeaderProtectionKey::from_bytes([0x11; 16]);
  let hp256 = Aes256HeaderProtectionKey::from_bytes([0x22; 32]);
  let mask128 = Aes128HeaderProtection::new(&hp128);
  let mask256 = Aes256HeaderProtection::new(&hp256);
  let gcm128 = Aes128Gcm::new(&Aes128GcmKey::from_bytes([0x33; 16]));
  let gcm256 = Aes256Gcm::new(&Aes256GcmKey::from_bytes([0x44; 32]));
  let nonce = Nonce96::from_bytes([0x55; 12]);
  let mut buffer128 = vec![0x66; BULK];
  let mut buffer256 = vec![0x77; BULK];

  let mut operations = [
    Operation {
      name: "aes128-key-setup",
      calls: 256,
      run: Box::new(|| {
        black_box(Aes128HeaderProtection::new(black_box(&hp128)));
      }),
    },
    Operation {
      name: "aes256-key-setup",
      calls: 256,
      run: Box::new(|| {
        black_box(Aes256HeaderProtection::new(black_box(&hp256)));
      }),
    },
    Operation {
      name: "aes128-block",
      calls: 4096,
      run: Box::new(|| {
        black_box(mask128.mask(black_box(&sample)));
      }),
    },
    Operation {
      name: "aes256-block",
      calls: 4096,
      run: Box::new(|| {
        black_box(mask256.mask(black_box(&sample)));
      }),
    },
    Operation {
      name: "aes128-gcm-seal-16k",
      calls: 16,
      run: Box::new(|| {
        black_box(
          gcm128
            .encrypt_in_place(&nonce, b"", black_box(&mut buffer128))
            .expect("seal"),
        );
      }),
    },
    Operation {
      name: "aes256-gcm-seal-16k",
      calls: 16,
      run: Box::new(|| {
        black_box(
          gcm256
            .encrypt_in_place(&nonce, b"", black_box(&mut buffer256))
            .expect("seal"),
        );
      }),
    },
  ];

  println!("# csv begin");
  println!("operation,calls,samples,min_ns,median_ns,bytes_per_call,stack_bytes");
  for operation in &mut operations {
    #[cfg(target_arch = "wasm32")]
    let stack_bytes = stack::high_water(&mut operation.run).to_string();
    #[cfg(not(target_arch = "wasm32"))]
    let stack_bytes = String::new();
    let nanos = time(operation);
    let bytes = if operation.name.ends_with("-16k") { BULK } else { 16 };
    println!(
      "{},{},{SAMPLES},{},{},{bytes},{stack_bytes}",
      operation.name,
      operation.calls,
      nanos[0],
      nanos[SAMPLES.strict_div(2)]
    );
  }
  println!("# csv end");
}
