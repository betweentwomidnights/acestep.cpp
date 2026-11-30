# Native runtime releases

Experimental Linux core/CUDA/Vulkan builds: [Linux packaging](LINUX_PACKAGING.md).

Version is declared once in `project(VERSION)` in CMakeLists.txt. `ace-server
--version` and `ace-train --version` print that bare version. The git revision
remains available as `build_revision` in props and in other CLI banners.

The release workflow follows sa3.cpp's packaging scripts: Windows 2022 with
CUDA 12.8.1/Vulkan SDK 1.4.350.0, plus universal macOS on macos-15 with arm64
Metal/CPU and x86_64 CPU. Each package records application/ggml hashes and
toolchains in `BUILD-INFO.json`. Linux source builds remain supported by the
existing build scripts and CI; the new release workflow packages Windows/macOS.

## Windows

Run `ci/package-windows.ps1 -Version v0.1.0`. It builds portable dynamic
backends, runs the self-contained CTests, checks the staged CPU startup probe,
and emits flat archives plus LF/no-BOM `SHA256SUMS`:

| Archive | Contents |
| --- | --- |
| `acestep-vX.Y.Z-windows-x64-core.zip` | Server, trainer, synthesis/LM/analysis/codec/quantizer tools, ggml core/CPU DLLs, notices and build metadata |
| `acestep-vX.Y.Z-windows-x64-cuda.zip` | Only `ggml-cuda.dll` |
| `acestep-vX.Y.Z-windows-x64-vulkan.zip` | Only `ggml-vulkan.dll` |
| `acestep-vX.Y.Z-windows-x64-standalone.zip` | Core + CUDA + Vulkan + CUDA runtime DLLs and NVIDIA EULA |

gary4local installs core plus its selected backend and shares `cudart-12.8`
with yuey and sa3. It must keep ACE's ggml DLLs in ACE's own directory:
ACE uses `GGML_MAX_NAME=128`; sharing CUDA does not mean sharing ggml DLLs.

The binaries link the MSVC/OpenMP runtimes dynamically (`MSVCP140`,
`VCRUNTIME140`, `VCRUNTIME140_1`, `VCOMP140`), and the core archive carries
them, from the redistributable folder of the Visual Studio that built it.
Windows loads DLLs from an executable's own folder before System32, so ACE runs
on the runtime it was built against whatever the machine has installed, and no
installer needs to put the Visual C++ Redistributable on the machine, or ask
for administrator rights to do it. The package script fails if that runtime is
older than the compiler, since binaries from a newer toolset can crash on an
older `msvcp140`, and `BUILD-INFO.json` records its version.
Both come from the build's own CMake configuration, never from whichever
Visual Studio is newest. The script also runs the staged
`ace-server.exe --props` under a DLL-load recorder and fails unless all four
runtime DLLs load from the package's own folder rather than System32.

`-CpuOnly -BuildDir build-release-cpu -OutDir dist-cpu` is a local contract
check, not a release GPU validation. `-CudaArch native` requires a separate
build directory and produces a local machine build, not a distributable one.
`-CudaRuntime` emits an optional runtime pack for local installer exercises;
gary4local owns publication of the shared CUDA runtime. Avoid `-SkipTests` for
release evidence. Model-free tests do not prove real-model GPU training.

### Reusing ggml-cuda

Compiling `ggml-cuda.dll` is over 90% of a Windows build: close to two hours on
a hosted runner. It depends only on the ggml pin, the CUDA toolkit, the
compiler, and how `CMakeLists.txt` and `ci/package-windows.ps1` configure ggml.
That includes `GGML_MAX_NAME=128`, which changes ggml's tensor layout, so a
`ggml-cuda.dll` built without it must never load beside ACE's ggml-base.
`ci\package-windows.ps1 -PrintGgmlCudaKey` names all of that, leaving out the
`project(VERSION)` line, so a version bump alone doesn't change it.

`release.yml` builds the DLL in its own job with `-GgmlCudaOnly`, through the
package's own configure line, and keeps it with the CUDA runtime as a 90-day
attested artifact named `ggml-cuda-<key>`. A later run with the same key
packages that build with `-PrebuiltCuda` instead of compiling, so a release
after a dry run takes minutes and ships the DLL the dry run tested. The
packaging job checks the build's attestation against this repository's
`release.yml`, and the package script refuses a bundle whose key isn't the one
the checkout computes. `BUILD-INFO.json` names the run and commit that built
the DLL. A pull request's build can't be attested, so it is kept under a name
no later run reuses. Dispatch with `-f rebuild_ggml_cuda=true` to compile
regardless.

With a prebuilt DLL the package itself configures `GGML_CUDA=OFF`, since
backends load at run time. `ACE_CACHE_CONFIG_ID` hashes the `GGML_*` options, so
packages built this way carry a different ID than one that compiled CUDA in the
same build. Training-cache keys already include the release version, so this
changes no cache a released build could have reused.

## macOS

On Apple Silicon run `ci/package-macos.sh --version v0.1.0`. The script builds
and tests both slices (x86_64 execution needs Rosetta), merges tools and dylibs,
rewrites imports to the flat archive, and probes startup outside that directory.
`acestep-vX.Y.Z-macos-universal.zip` and `SHA256SUMS-macos` are the outputs.
The macOS deployment target is 13.3. Metal is arm64-only in this package. The
arm64 backend loads the precompiled `default.metallib`, or `default-bf16.metallib`
on macOS 14+ devices with BF16, from beside its dylib instead of compiling shaders
at startup; builds with an OS 26 SDK also ship `ggml-tensor.metallib`. Building
needs Xcode and its Metal Toolchain.

Published releases require Developer ID signing and accepted notarization.
The workflow reads the same `MACOS_CERT_P12`, `MACOS_CERT_PASSWORD`,
`APPLE_TEAM_ID`, `APPLE_NOTARY_KEY_P8`, `APPLE_NOTARY_KEY_ID`, and
`APPLE_NOTARY_ISSUER_ID` secrets as the sibling repositories. Local scripts use
`ACE_SIGN_IDENTITY`, `ACE_NOTARY_KEY` (P8 file path), `ACE_NOTARY_KEY_ID`, and
`ACE_NOTARY_ISSUER`. Dry runs may use ad-hoc signing. A signed ZIP is notarized;
bare binaries cannot be stapled. Actual current-revision Metal LoRA training
still requires a separate real-model acceptance test.

### Building macOS on a self-hosted Mac

Hosted macOS arm64 runners are often unavailable: the job is cancelled with
"not acquired by Runner of type hosted even after multiple attempts". When that
happens, dispatch the macOS package onto the maintainer's Apple silicon Mac:

```
gh workflow run release.yml --ref <branch> -f platforms=macos -f macos_runner=self-hosted
gh workflow run release.yml --ref <branch> -f tag=vX.Y.Z -f platforms=macos -f macos_runner=self-hosted
```

The first is a dry run. The second builds, signs, notarizes, attests and
attaches to an existing release. Only a dispatch can pick the Mac: a release
event, and anything a pull request starts, has no inputs and runs hosted. The
job takes Xcode from `/Applications/Xcode_26.2.app` when it exists, otherwise
the selected Xcode, and needs the macOS 26 SDK. The signing keychain it creates
is removed afterwards and the user's keychain search list restored.

Setting up the Mac, once per repository:

1. The repository requires approval before running workflows from **all**
   outside contributors (Settings → Actions → General → "Fork pull request
   workflows from outside collaborators"). The repository is public; with
   anything less, a pull request from a returning contributor could run its own
   workflow on the Mac.
2. Install Xcode 26, Rosetta (`softwareupdate --install-rosetta
   --agree-to-license`), CMake and the GitHub CLI.
3. Settings → Actions → Runners → New self-hosted runner, macOS, ARM64, and
   follow its commands in a folder of their own. Keep the default labels
   (`self-hosted`, `macOS`, `ARM64`). Each repository registers its own runner,
   since the account has no organization to share one; one Mac can run them all.
4. Run it as a service (`./svc.sh install && ./svc.sh start`) or with `./run.sh`
   while a release needs it. The service keeps the `PATH` from when it was
   configured, so configure it from a shell where `cmake` and `gh` are found. The
   Mac has to be awake and online for the job.

## Supervisor contract

`ace-server --props` prints JSON to stdout, loads backend libraries and
initializes the selected device, then exits without binding a port or loading
model weights. `devices` reports backend names, device names/types and
free/total bytes. Metal is reported as `Metal` for the installer, with raw `registry_backend=MTL`
and devices such as `MTL0`;
`--device metal` and `ACE_DEVICE=metal` resolve that alias. Explicit unavailable
devices fail. Backend aliases prefer discrete GPUs over integrated GPUs;
exact device names preserve the caller's choice. Discover indices from props
rather than assuming `Vulkan0` always names the same GPU. Device aliases also
work in `GGML_BACKEND` for the CLI tools.

| Environment | CLI override |
| --- | --- |
| `ACE_MODELS_DIR` | `--models` |
| `ACE_ADAPTERS_DIR` | `--adapters` |
| `ACE_HOST` | `--host` |
| `ACE_PORT` | `--port` |
| `ACE_DEVICE` (then `GGML_BACKEND`) | `--device` |
| `ACE_ADAPTER_MODE` | `--adapter-mode` |

`GET /health` is the liveness endpoint. Serving requires a model registry;
the installation probe does not. CLI options override environment settings.
The server defaults to functional adapters so Q4 bases remain untouched;
`--adapter-mode merge` preserves the historical opt-in merge path. Synthesis
CLI behavior is unchanged; pass its existing functional adapter option explicitly.

`training.xl_base_low_memory_encoding=Q4_K_M` advertises the intended small-GPU
training path. This is not an automatic memory-fit guarantee. We deliberately
do not reuse yuey's model-specific VRAM thresholds as ACE training thresholds.
The application must select family and exact GGUF explicitly and account for
rank, windows, microbatch size, resident services and current free memory.

## First release gate

1. Package-script/CMake/workflow pull requests automatically build dry-run
   artifacts. Alternatively, dispatch `release` with an empty tag to build
   the selected branch as workflow artifacts. No release is published by a dry run.
2. Inspect both platforms' packages, provenance and checksum files. Exercise
   core + CUDA with the shared runtime, core + Vulkan, and standalone extraction
   outside the repository. Confirm the selected device really runs the workload.
3. Complete current-revision Metal LoRA/Q4/resume/inference acceptance and
   gary4local migration gates described in `GARY4LOCAL_READINESS.md` before
   claiming those integrations or backend paths as validated.
4. Create the matching version tag/release only after accepting the dry run.
   Published-release jobs sign/notarize macOS and attach build attestations.
5. Pin real URLs/hashes in gary4local with its pin script only after adding a
   Carey native candidate and API/job adaptation. The generic installer contract
   alone does not replace Carey's Python endpoints. Do not overwrite pinned assets.

Model downloads are separate: install one text encoder and VAE, the desired
DiT family/encoding, and an LM for LM/understand tasks. Native training accepts
paired WAV/metadata files and requires `--dit`, `--text-encoder`, or `--vae` when
that bucket has multiple installed variants. See `ace-train --help` for options.
