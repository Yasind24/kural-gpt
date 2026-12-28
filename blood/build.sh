#!/bin/sh
# Tests the Blood meter and builds it to blood/web/meter.wasm. Written for Blood 0.0.25; the
# language breaks between releases. Needs Clang 16+ and wasm-ld.
set -eu
cd "$(dirname "$0")/meter"
blood test
blood build kural.wasm.kural_check --emit cdylib --target wasm32-unknown-unknown -o ../web/meter.wasm
ls -l ../web/meter.wasm
