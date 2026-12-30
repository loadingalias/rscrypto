//! What `std` supplies on the other targets. The linked program is reviewed and never runs.

use core::alloc::{Allocator, GlobalAlloc, Layout};
use core::ptr::NonNull;

use crate::ARENA;

struct Heap;

// SAFETY: each block comes from the review arena, whose blocks stay valid for the whole program.
unsafe impl GlobalAlloc for Heap {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    (&ARENA)
      .allocate(layout)
      .map_or(core::ptr::null_mut(), |block| block.cast::<u8>().as_ptr())
  }

  unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
    if let Some(block) = NonNull::new(block) {
      // SAFETY: the caller passes a block of this allocator with its layout.
      unsafe { (&ARENA).deallocate(block, layout) };
    }
  }
}

#[global_allocator]
static HEAP: Heap = Heap;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
  loop {}
}

/// The entry that the linker expects.
#[unsafe(no_mangle)]
extern "C" fn _start() -> ! {
  crate::main();
  loop {}
}
