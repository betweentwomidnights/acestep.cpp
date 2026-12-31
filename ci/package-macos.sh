#!/usr/bin/env bash
# Build the flat universal macOS runtime: arm64 Metal/CPU and x86_64 CPU.
# Uses shared ggml dylibs, rewrites imports to @loader_path, then signs every
# executable/dylib with Developer ID and notarizes the zip. Bare binaries in a
# zip cannot be stapled; Gatekeeper checks the notarization ticket online.
# ACE_SIGN_IDENTITY, ACE_NOTARY_KEY (P8 path), ACE_NOTARY_KEY_ID and
# ACE_NOTARY_ISSUER provide credentials. --require-signing rejects missing ones.
# Usage: ci/package-macos.sh --version v0.1.1 [--jobs 3] [--require-signing]
# Builds and tests both slices on Apple Silicon with Rosetta (macOS 15+).
set -euo pipefail

VERSION=""
BUILD_DIR="build-dist-macos"
OUT_DIR="dist"
SKIP_TESTS=0
REQUIRE_SIGNING=0
JOBS=4
DEPLOYMENT_TARGET="13.3"

fail() { echo "package-macos: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --version) VERSION="$2"; shift ;;
    --build-dir) BUILD_DIR="$2"; shift ;;
    --out-dir) OUT_DIR="$2"; shift ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --require-signing) REQUIRE_SIGNING=1 ;;
    --jobs) JOBS="$2"; shift ;;
    -h|--help) sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) fail "unknown option: $1" ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

[[ "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "--version must look like v0.1.0"
[ "$(uname -s)" = Darwin ] || fail "this script builds the macOS package; run it on a Mac"
[ "$(uname -m)" = arm64 ] || fail "build on Apple Silicon: only there can the Metal slice be checked"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || fail "--jobs must be positive"

# The script clears its staging and output folders, so keep both inside this checkout.
abspath() { case "$1" in /*) echo "$1" ;; *) echo "$ROOT/$1" ;; esac; }
BUILD_PATH="$(abspath "$BUILD_DIR")"
OUT_PATH="$(abspath "$OUT_DIR")"
for p in "$BUILD_PATH" "$OUT_PATH"; do
  case "$p/" in "$ROOT"/?*) ;; *) fail "$p must be inside $ROOT" ;; esac
  case "$p" in *..*) fail "$p must not contain .." ;; esac
done


SIGN=0
if [ -n "${ACE_SIGN_IDENTITY:-}" ]; then SIGN=1; fi
NOTARIZE=0
if [ -n "${ACE_NOTARY_KEY:-}" ] && [ -n "${ACE_NOTARY_KEY_ID:-}" ] && [ -n "${ACE_NOTARY_ISSUER:-}" ]; then
  NOTARIZE=1
  [ -f "$ACE_NOTARY_KEY" ] || fail "ACE_NOTARY_KEY $ACE_NOTARY_KEY does not exist"
fi
if [ "$REQUIRE_SIGNING" = 1 ] && { [ "$SIGN" = 0 ] || [ "$NOTARIZE" = 0 ]; }; then
  fail "--require-signing: ACE_SIGN_IDENTITY and the ACE_NOTARY_* variables must all be set"
fi
if [ "$NOTARIZE" = 1 ] && [ "$SIGN" = 0 ]; then fail "notarizing needs ACE_SIGN_IDENTITY too"; fi

command -v cmake >/dev/null || fail "cmake is not on PATH"
CTEST="$(dirname "$(command -v cmake)")/ctest"
ROSETTA=0
if arch -x86_64 /usr/bin/true 2>/dev/null; then ROSETTA=1; fi

echo "acestep.cpp  $(git rev-parse --short HEAD)"
echo "ggml       $(git -C ggml rev-parse HEAD)"
echo "version    $VERSION"
echo "macOS      $(sw_vers -productVersion), deployment target $DEPLOYMENT_TARGET"
# sed reads all of xcodebuild's output: with head, xcodebuild crashes on the closed pipe.
XCODE="$(xcodebuild -version 2>/dev/null | sed -n 1p)"
echo "xcode      $XCODE"
echo "signing    $([ "$SIGN" = 1 ] && echo "Developer ID" || echo "ad-hoc (local check only)")"
echo "notarize   $([ "$NOTARIZE" = 1 ] && echo yes || echo no)"
echo "rosetta    $([ "$ROSETTA" = 1 ] && echo "yes: the x86_64 slice is tested" || echo "no: the x86_64 slice is built but not run")"

# --- build and stage ---------------------------------------------------------
build_slice() {
  cmake -S . -B "$BUILD_PATH/$1" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES="$1" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET" \
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
    -DGGML_METAL="$2" -DGGML_METAL_EMBED_LIBRARY=OFF \
    -DGGML_METAL_MACOSX_VERSION_MIN="$DEPLOYMENT_TARGET" -DGGML_METAL_PRECOMPILE_BF16="$2" \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DBUILD_TESTING=ON
  cmake --build "$BUILD_PATH/$1" --config Release --parallel "$JOBS"
}
build_slice arm64 ON
build_slice x86_64 OFF
ARM="$BUILD_PATH/arm64"
X86="$BUILD_PATH/x86_64"
if [ "$SKIP_TESTS" = 0 ]; then
  "$CTEST" --test-dir "$BUILD_PATH/arm64" -C Release --output-on-failure
  if [ "$ROSETTA" = 1 ]; then
    "$CTEST" --test-dir "$BUILD_PATH/x86_64" -C Release --output-on-failure
  fi
fi
STAGE="$BUILD_PATH/package/macos"
rm -rf "$BUILD_PATH/package"
mkdir -p "$STAGE"
TOOLS=(ace-server ace-train ace-synth ace-lm ace-understand ace-audio-analyze quantize neural-codec mp3-codec)
BINARIES=()
SLICES="$BUILD_PATH/package/slices"
mkdir -p "$SLICES"
# Copy one architecture's build without its LC_RPATHs, which name this machine's build folders. The
# package needs none: every import becomes @loader_path below. install_name_tool can't delete an rpath
# that only one slice of a universal file has, so this comes before lipo.
thin() {  # source, destination
  local rpaths rpath
  cp "$1" "$2"
  rpaths="$(otool -l "$2" | awk '$1 == "cmd" { found = ($2 == "LC_RPATH") }
    found && $1 == "path" { sub(/^ *path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print }')"
  while IFS= read -r rpath; do
    [ -z "$rpath" ] || install_name_tool -delete_rpath "$rpath" "$2"
  done <<< "$rpaths"
}
universal() {  # arm64 build, x86_64 build, name in the package
  thin "$1" "$SLICES/arm64"
  thin "$2" "$SLICES/x86_64"
  lipo -create "$SLICES/arm64" "$SLICES/x86_64" -output "$STAGE/$3"
}
for tool in "${TOOLS[@]}"; do
  universal "$ARM/$tool" "$X86/$tool" "$tool"
  BINARIES+=("$tool")
done
# Merge each dylib's soname once. Metal is arm64-only; Intel has the CPU backend.
while IFS= read -r arm; do
  name="$(basename "$arm")"
  if ! [[ "$name" =~ ^libggml[-a-z]*\.[0-9]+\.dylib$ ]]; then continue; fi
  x86="$(find -L "$BUILD_PATH/x86_64" -type f -name "$name" -print -quit)"
  if [ -n "$x86" ]; then
    universal "$arm" "$x86" "$name"
  elif [[ "$name" =~ ^libggml-metal\.[0-9]+\.dylib$ ]]; then
    thin "$arm" "$STAGE/$name"
  else
    fail "no Intel counterpart for $name"
  fi
  BINARIES+=("$name")
done < <(find -L "$BUILD_PATH/arm64" -type f -name '*.dylib')
compgen -G "$STAGE/libggml.[0-9]*.dylib" >/dev/null || fail "no libggml dylib staged"
# Rewrite all non-system imports to the flat package before codesigning.
for name in "${BINARIES[@]}"; do
  file="$STAGE/$name"
  case "$name" in *.dylib) install_name_tool -id "@rpath/$name" "$file" ;; esac
  while IFS= read -r dep; do
    case "$dep" in /usr/lib/*|/System/Library/*) continue ;; esac
    [ "$dep" != "@rpath/$name" ] || continue
    base="$(basename "$dep")"
    [ -f "$STAGE/$base" ] || fail "$name depends on unstaged $dep"
    install_name_tool -change "$dep" "@loader_path/$base" "$file"
  done < <(otool -L "$file" | awk '/^[[:space:]]/ {print $1}' | sort -u)
  codesign --force --sign - "$file"
done
for tool in ace-server ace-train; do
  for a in arm64 x86_64; do
    [ "$a" = x86_64 ] && [ "$ROSETTA" = 0 ] && continue
    reported="$(arch -"$a" "$STAGE/$tool" --version 2>/dev/null)"
    [ "v$reported" = "$VERSION" ] || fail "$tool reports $reported instead of $VERSION"
  done
done
cp LICENSE "$STAGE/"
cp vendor/minimp3/minimp3.h "$STAGE/minimp3-source.h"
cp docs/packaging.md "$STAGE/RUNTIME_README.md"
cp docs/THIRD_PARTY_NOTICES.md "$STAGE/"
cp ggml/LICENSE "$STAGE/LICENSE-ggml.txt"
cp vendor/cpp-httplib/LICENSE "$STAGE/LICENSE-cpp-httplib.txt"
cp ci/LICENSE-yyjson.txt "$STAGE/LICENSE-yyjson.txt"
cp vendor/sa3-analysis/LICENSE.txt "$STAGE/LICENSE-sa3-analysis.txt"
cp vendor/signalsmith-linear/LICENSE.txt "$STAGE/LICENSE-signalsmith-linear.txt"
# Read from beside the executables by the understand pass (genres).
cp vendor/ace-step/genres_vocab.txt "$STAGE/genres_vocab.txt"
cp vendor/ace-step/LICENSE.txt "$STAGE/LICENSE-ace-step.txt"
cp ci/standalone-README.txt "$STAGE/README.txt"
# Stage Metal data beside the backend. The tensor API library requires an OS 26 SDK.
cp "$ARM/default.metallib" "$ARM/default-bf16.metallib" "$STAGE/"
METAL_SDK_VERSION="$(xcrun --sdk macosx --show-sdk-version)"
if [ "${METAL_SDK_VERSION%%.*}" -ge 26 ]; then
  cp "$ARM/ggml-tensor.metallib" "$STAGE/"
fi
DIRTY=false
[ -z "$(git status --porcelain --untracked-files=no)" ] || DIRTY=true
cat > "$STAGE/BUILD-INFO.json" <<EOF
{
  "service": "acestep", "version": "$VERSION",
  "commit": "$(git rev-parse HEAD)", "dirty": $DIRTY,
  "ggml_commit": "$(git -C ggml rev-parse HEAD)",
  "platform": "macos-universal",
  "architectures": {"arm64": ["metal", "cpu"], "x86_64": ["cpu"]},
  "macos_deployment_target": "$DEPLOYMENT_TARGET", "xcode": "$XCODE",
  "signed": $([ "$SIGN" = 1 ] && echo true || echo false),
  "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
# No folder of the build machine: on a maintainer's Mac it names the account.
paths="$(grep -rlaF -e "$ROOT/" -e "$HOME/" "$STAGE" || true)"
[ -z "$paths" ] || fail "the package contains this machine's folder paths: $paths"

# --- sign -------------------------------------------------------------------
#
# Hardened runtime with no entitlements: nothing here JITs or loads foreign code. The
# secure timestamp is required for notarization. The Metal libraries are data files in
# the notarized archive.

if [ "$SIGN" = 1 ]; then
  for f in "${BINARIES[@]}"; do
    codesign --force --options runtime --timestamp --sign "$ACE_SIGN_IDENTITY" "$STAGE/$f"
    codesign --verify --strict --verbose=2 "$STAGE/$f"
  done
  codesign -dvv "$STAGE/ace-server" 2>&1 | grep -E '^(Authority|TeamIdentifier|Timestamp)=' | sed -n '1,3p'
fi

# --- precompiled Metal --------------------------------------------------------
#
# The arm64 backend must load the precompiled Metal libraries staged beside it,
# not compile shaders when a service starts. Check from outside the package: the
# BF16 library where the device supports it, then the base library with BF16 off.
METAL_STAGE="$(cd "$STAGE" && pwd -P)"
METAL_SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/acestep-metal-check.XXXXXX")"
metal_probe() {  # accepted libraries (space-separated), then the command to run
  local accept="$1" log loaded name
  shift
  log="$METAL_SCRATCH/probe.log"
  (cd "$METAL_SCRATCH" && "$@") >/dev/null 2>"$log" || { cat "$log" >&2; fail "Metal probe failed: $*"; }
  loaded="$(sed -n "s/^ggml_metal_library_init: loading '\(.*\)'\$/\1/p" "$log" | head -n 1)"
  for name in $accept; do
    if [ "$loaded" = "$METAL_STAGE/$name" ] && grep -q '^ggml_metal_library_init: loaded in ' "$log"; then
      echo "Metal: loaded the packaged $name"
      return 0
    fi
  done
  cat "$log" >&2
  fail "the packaged Metal backend did not load ${accept// / or } (loaded: ${loaded:-nothing}): $*"
}
for name in default.metallib default-bf16.metallib; do
  [ -s "$STAGE/$name" ] || fail "$name is not staged"
done
metal_probe "default.metallib default-bf16.metallib" "$STAGE/ace-server" --props
metal_probe default.metallib env GGML_METAL_BF16_DISABLE=1 "$STAGE/ace-server" --props
rm -rf "$METAL_SCRATCH"

# Probe both packaged slices from outside the package directory.
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/acestep-package-check.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
for a in arm64 x86_64; do
  [ "$a" = x86_64 ] && [ "$ROSETTA" = 0 ] && continue
  (cd "$SCRATCH"; arch -"$a" "$STAGE/ace-server" --props --device cpu > "props-$a.json")
  /usr/bin/python3 - "$SCRATCH/props-$a.json" "$VERSION" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p['version'] == sys.argv[2][1:]
assert any(d['backend'] == 'CPU' for d in p['devices'])
PY
done
# --- zip, notarize, checksum --------------------------------------------------

mkdir -p "$OUT_PATH"
for f in "$OUT_PATH"/*; do
  [ -e "$f" ] || continue
  case "$(basename "$f")" in
    acestep-v*-macos-universal.zip|SHA256SUMS-macos) rm -f "$f" ;;
    *) fail "$OUT_PATH holds files that are not macOS package outputs: $(basename "$f")" ;;
  esac
done

ZIP_NAME="acestep-$VERSION-macos-universal.zip"
ZIP="$OUT_PATH/$ZIP_NAME"
# Flat at the root, like the Windows zips. ditto keeps the signatures and modes intact.
ditto -c -k --norsrc "$STAGE" "$ZIP"

if [ "$NOTARIZE" = 1 ]; then
  echo "notarizing $ZIP_NAME"
  result="$(xcrun notarytool submit "$ZIP" --key "$ACE_NOTARY_KEY" --key-id "$ACE_NOTARY_KEY_ID" \
            --issuer "$ACE_NOTARY_ISSUER" --wait --timeout 30m --output-format json)" || true
  status="$(printf '%s' "$result" | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin).get("status",""))' 2>/dev/null || true)"
  id="$(printf '%s' "$result" | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
  echo "notarization $id: ${status:-no status}"
  if [ "$status" != "Accepted" ]; then
    echo "$result" >&2
    [ -n "$id" ] && xcrun notarytool log "$id" --key "$ACE_NOTARY_KEY" --key-id "$ACE_NOTARY_KEY_ID" \
                      --issuer "$ACE_NOTARY_ISSUER" >&2 || true
    fail "notarization was not accepted"
  fi
fi

( cd "$OUT_PATH" && shasum -a 256 "$ZIP_NAME" > SHA256SUMS-macos )
printf '%-36s %8s MB  %s\n' "$ZIP_NAME" "$(du -m "$ZIP" | cut -f1)" "$(cut -d' ' -f1 "$OUT_PATH/SHA256SUMS-macos")"
echo "package -> $OUT_PATH"
