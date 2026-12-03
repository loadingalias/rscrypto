//! Owners that start as all-zero bytes, which construction then fills in place.
//!
//! `Box::new_in(value, alloc)` takes its value by value. An unoptimized build
//! keeps that value, and the copies that `Box::new_in` makes, on the stack:
//! three copies of an 81 KB ML-DSA-87 storage. [`boxed_in`] asks the allocator
//! for zeroed memory instead, so the value never exists outside its allocation.

#[cfg(feature = "alloc")]
use alloc::{alloc::handle_alloc_error, boxed::Box};
#[cfg(feature = "alloc")]
use core::{
  alloc::{Allocator, Layout},
  ptr::NonNull,
};

/// A type whose value with every byte zero is valid.
///
/// # Safety
///
/// All-zero bytes must form a valid value of the type. For a struct, the
/// implementation is next to an exhaustive pattern that passes each field to
/// [`fields`], so a field that is not `Zeroed`, or a new field, stops the build.
pub(crate) unsafe trait Zeroed {}

// SAFETY: every bit pattern of an integer is a valid value.
unsafe impl Zeroed for u8 {}
// SAFETY: every bit pattern of an integer is a valid value.
unsafe impl Zeroed for u16 {}
// SAFETY: every bit pattern of an integer is a valid value.
unsafe impl Zeroed for u32 {}
// SAFETY: an array is its elements with no padding, so zero elements form a valid array.
unsafe impl<T: Zeroed, const N: usize> Zeroed for [T; N] {}

/// Compile-time proof that a struct field is [`Zeroed`].
pub(crate) const fn fields<T: Zeroed>(_: &T) {}

/// A fresh block from `alloc` with `T`'s layout and every byte zero.
///
/// Allocation failure is handled as by `Box::new_in`.
#[cfg(feature = "alloc")]
pub(crate) fn zeroed_block<T, A: Allocator>(alloc: &A) -> NonNull<T> {
  let layout = Layout::new::<T>();
  let Ok(memory) = alloc.allocate_zeroed(layout) else {
    handle_alloc_error(layout)
  };
  memory.cast()
}

/// A box from `alloc` that holds `T`'s all-zero value, which the allocator wrote.
///
/// Allocation failure is handled as by `Box::new_in`.
#[cfg(feature = "alloc")]
pub(crate) fn boxed_in<T: Zeroed, A: Allocator>(alloc: A) -> Box<T, A> {
  let block = zeroed_block::<T, A>(&alloc);
  // SAFETY: `block` is a fresh block from `alloc` with `T`'s layout, and the box frees it through `alloc` with the
  // same layout. Every byte is zero, which `T: Zeroed` makes a valid `T`.
  unsafe { Box::from_raw_in(block.as_ptr(), alloc) }
}
