#!/usr/bin/env bash
# libtest exits successfully for empty and ignored selections. Check the run itself.
run_libtest() {
  local expected=$1
  shift
  "$@" --format pretty --color never |
    awk -v expected="$expected" '
      { print; fflush() }
      /^test result: / { reports++ }
      /^test result: ok\. [0-9]+ passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out/ {
        passed = $4
        filtered = $12
      }
      END {
        if (reports == 1 && passed > 0 && (expected == "all" ? filtered == 0 : passed == expected)) exit 0
        print "Expected " expected " tests to pass without skips; found " passed + 0 > "/dev/stderr"
        exit 1
      }'
}
