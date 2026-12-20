# Pedal source provenance

The source base is [Speedy v0.4.0](https://github.com/DevDock-AI/Speedy/tree/8f0d2e38da87896a0c0d69abda34005339b80f20).
This revision retains the [MIT grant](https://github.com/DevDock-AI/Speedy/blob/8f0d2e38da87896a0c0d69abda34005339b80f20/LICENSE)
for the Strata and Speedy contributions. Keep [LICENSE](../LICENSE) and [NOTICE](../NOTICE)
together. A later local build of Speedy served as the measurement reference. Its source
tree, executable, compiled objects and working patch are excluded from this distribution.

## Additional upstream code

Each listed commit comes directly from the Strata project. Parentheses link to
the license at the revision that supplied the code.

| Revision | Author | Port |
| --- | --- | --- |
| [24c6c2f68](https://github.com/Niko1221/Strata/commit/24c6c2f68206eb0d5f56941adda34ee1983cff21) ([MIT](https://github.com/Niko1221/Strata/blob/24c6c2f68206eb0d5f56941adda34ee1983cff21/LICENSE)) | sergqwer | Host and device cache admission for mapped fetches. Adapted to the base version's parallel and serial paths. |
| [d312a945b](https://github.com/Niko1221/Strata/commit/d312a945bae1fc453f932074dc6cc3f3ccf7b5ef) ([MIT](https://github.com/Niko1221/Strata/blob/d312a945bae1fc453f932074dc6cc3f3ccf7b5ef/LICENSE)) | Niko1221 | Prevent automatic asynchronous swaps while fetch admission is active. |
| [14a85eca9](https://github.com/Niko1221/Strata/commit/14a85eca9127d8afcbf48b6ad14eb14a8a609813) ([MIT](https://github.com/Niko1221/Strata/blob/14a85eca9127d8afcbf48b6ad14eb14a8a609813/LICENSE)) | Niko1221 | Fused QSA normalization and rotary embedding, with the bitwise comparison test. Opt-in here. |
| [243fdb213](https://github.com/Niko1221/Strata/commit/243fdb213c270ffd0be76c17c7d1cc3d4a2361dd) ([MIT](https://github.com/Niko1221/Strata/blob/243fdb213c270ffd0be76c17c7d1cc3d4a2361dd/LICENSE)) | hanchengme | Bound speculative window commits by the output budget and first stop token (#4677). Adapted both server loops. |
| [13eedf552](https://github.com/Niko1221/Strata/commit/13eedf552417a6a791a7d13c6597e24300ee3a09) ([MIT](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/LICENSE)) | Niko1221 | Enable the bound by default. The helper header and its C++ test are unchanged from this revision. |

## Project changes

The local optimization work was ported as individual additions into the MIT tree.
Existing context and replaced lines came from the MIT base and the ports above.
Local changes include CPU task partitioning and hidden-state quantization in the pool,
IQ4_NL row prefetch in the AVX2 kernel, deferred PLE locking and opt-in IQ3 split transfers.
The reuse planner reserves read slots before choosing eviction candidates. It keeps main
cache destinations intact. A separate allocation holds exact copies. The first populated
request may read them back and compare every byte. Each request ends with empty tags.
Pedal implements the greedy sampling merge locally. The change was tested against
observed request behavior. An explicit greedy request retains only caller-supplied
history penalties. Positive temperatures keep the usual defaults.

## Dependencies and exclusions

- The CUDA build uses the CMake pin [ggml from llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d) and its [license](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/LICENSE).
  It builds the separate quantization library from source.
- Bundled components retain their notices under `third_party/`, `licenses/` and
  `serve/web/vendor/`. Runtime libraries, CUDA and Python dependencies have their own terms.
- Users supply all model weights, pack, tokenizer, MTP files and expert profile.
  Distribute no local model files or generated caches. The optional vision worker used
  in workstation tests is a separate external program.
- The source export uses a Git tree allowlist. It omits model and benchmark data,
  local profiles, logs, binaries, Git history, installers, update scripts, CI workflows
  and the desktop app. The public repository starts with the reviewed source snapshot.
  Retain these notices when redistributing it.
