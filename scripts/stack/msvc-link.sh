#!/usr/bin/env bash
# Links a Windows MSVC program for `frames.py`, on a host without the Windows SDK. The program is reviewed, never run.
#
# Each symbol that no input defines becomes an import with its own name. So the review sees a call of `HeapAlloc`
# or of the C runtime's `memcpy` by name. `/debug:symtab` adds the names of the functions.
set -euo pipefail

llvm="$(rustc --print sysroot)/lib/rustlib/$(rustc --print host-tuple)/bin"
temporary="$(mktemp -d)"
trap 'rm -rf -- "$temporary"' EXIT

inputs=()
arguments=()
for argument in "$@"; do
	case "$argument" in
	*.lib | /defaultlib:* | /NATVIS*) continue ;; # The imports below replace each library.
	*.o | *.rlib) inputs+=("$argument") ;;
	esac
	arguments+=("$argument")
done

symbols() {
	"$llvm/llvm-nm" "$1" --just-symbol-name "${inputs[@]}" | sed -E '/^$|:$/d; s/^__imp_//' | sort -u
}
{
	printf 'LIBRARY review.dll\nEXPORTS\n'
	comm -23 <(symbols --undefined-only) <(symbols --defined-only)
} >"$temporary/imports.def"
# One LLVM program holds both tools, and its name selects the tool.
(exec -a llvm-dlltool "$llvm/llvm-ar" -m "$MSVC_LINK_MACHINE" -d "$temporary/imports.def" -l "$temporary/imports.lib")
"$llvm/rust-lld" -flavor link "${arguments[@]}" "$temporary/imports.lib" /nodefaultlib /debug:symtab /entry:main /subsystem:console
