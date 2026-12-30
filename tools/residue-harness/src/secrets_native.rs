//! Native residue survey: which words of its dead stack depend on the secrets of a call.
//!
//! Each row runs the calls of one operation on private, painted stacks, two times with each of two input sets.
//! A 4-byte word fails the row when each set leaves the same word both times, and the sets leave different
//! words. So the survey needs no list of secrets, and it also finds intermediate values that no list names.
//! Bytes that the calls make public and addresses in the heap do not count.
//!
//! The frame of the probe is a part of the painted stack. So a call that consumes a secret must clear the
//! memory of its argument. The probe drops each returned owner in place, and it clears each returned array.
//!
//! An argument that names a CPU capability leaves it out, so that a slower kernel runs. Each other argument
//! selects the rows whose names contain it.

cfg_select! {
  any(
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
    all(target_arch = "x86_64", any(target_os = "macos", target_os = "linux", windows))
  ) => {
    mod native_stack;
    mod survey;

    fn main() {
      std::process::exit(if survey::run_all() { 0 } else { 1 });
    }
  }
  _ => {
    fn main() {
      eprintln!("the native residue survey requires macOS or Linux on AArch64 or x86-64, or Windows on x86-64");
      std::process::exit(2);
    }
  }
}
