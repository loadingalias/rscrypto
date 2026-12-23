# Password hashing in reused memory

Argon2 and scrypt need a large workspace for each password.
The `_with_memory` methods use blocks that you lend, so an application can allocate them once.

| Method | Workspace | Computed digest |
| --- | --- | --- |
| `derive` | Allocated in each call | Your output slice |
| `derive_with_memory` | Your blocks | Your output slice |
| `verify` | Allocated in each call | Allocated, as long as the expected digest |
| `verify_with_memory` | Your blocks | Allocated, as long as the expected digest |
| `verify_password` | Allocated after the record is approved | 32 bytes on the stack |
| `verify_password_with_memory` | Your blocks | 32 bytes on the stack |

`Argon2idPassword` and `ScryptPassword` have the last two, which verify PHC records.
For a pepper and associated data, Argon2 also has `derive_with_context_and_memory` and
`verify_password_with_context_and_memory`.

## Lend a workspace

1. Get the block count from `Argon2Params::memory_blocks()` or `ScryptParams::memory_blocks()`.
   An `Argon2Block` holds 1,024 bytes, and a `ScryptBlock` holds 64 bytes.
2. Allocate the blocks once. `Vec::new_in` takes your allocator, and `try_reserve_exact` reports an allocation failure.
3. Pass the slice to each call. One slice serves one call at a time.

The [password-hashing example](../examples/password_hashing.rs) runs this pattern.

A PHC record names its own parameters, so size the workspace for the largest record that the verifier accepts.
With `new`, that is the profile that generates new records.
With `with_limits`, it is the profile that you gave to `for_profile`.

## Guarantees

- A call checks its inputs, the record, and the workspace size first. A rejected call does not change the workspace.
- A call uses only the first `memory_blocks()` blocks and ignores their old contents.
  It clears them before it returns, also after a mismatch or an unwinding panic. It does not change the other blocks.
- PHC verification returns the same opaque `VerificationError` for a malformed record, a record over the limits,
  a short workspace, and a wrong password.
- After a match, PHC verification returns `Current` or `NeedsRehash`.

## Limits

- `argon2`, `scrypt`, and `phc-strings` enable `alloc`, even if you use only lent memory. `pbkdf2` does not.
- PHC verification in lent memory does not allocate. With `parallel`, Rayon can allocate when it schedules an eligible Argon2 call.
- Reuse saves the allocation. Each call still fills and clears its blocks.
- The timing claim for password hashing is best effort. See [`ct.toml`](../ct.toml).
