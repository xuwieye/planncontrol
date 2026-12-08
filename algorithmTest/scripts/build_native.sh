#!/usr/bin/env bash
set -euo pipefail

module_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
native_dir="$module_dir/d405_handeye/cleanbot_hardware/native"
compiler="${CXX:-g++}"

"$compiler" -std=c++17 -O2 -shared -fPIC -pthread -Wall -Wextra -Werror \
  "$native_dir/canfd_stream.cpp" -o "$native_dir/libcanfd_stream.so"
if [[ "${1:-}" == "--with-test-stub" ]]; then
  "$compiler" -std=c++17 -O2 -shared -fPIC -pthread \
    "$module_dir/tests/canfd_test_stub.cpp" -o "$module_dir/tests/libcanfd_test_stub.so"
fi
