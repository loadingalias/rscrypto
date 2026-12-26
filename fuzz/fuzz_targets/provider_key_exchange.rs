#![no_main]

#[path = "../target_impls/provider_key_exchange.rs"]
mod target_impl;

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
  target_impl::run(data);
});
