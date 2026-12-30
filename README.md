# llama sandbox

A collection of experiments related to LLM inference.

## Projects

* [llama-duo](llama-duo/) - asynchronous/distributed speculative decoding for llama3
* [moe-inspect](moe-inspect/) - estimate per-token bytes read for GGUF models (MoE-aware)
* [quant-sampling](quant-sampling/) - find optimal sampling temperature for quantized models via KL divergence
* [kv-transfer](kv-transfer/) - test KV cache transfer between quantization levels
* [gemma4-2b-bench](gemma4-2b-bench/) - prefill and token generation throughput benchmark for Gemma4-E2B across quant levels
* [validation-bench](validation-bench/) - AI coding benchmark harness evaluating models on code generation tasks via tool calling
* [server-n-bench](server-n-bench/) - performance testing for llama.cpp server for multiple completions of the same prompt
* [llama-variance](llama-variance/) - single-shot variance study: n=N completions per request, scored independently against a fixed task, to study how much of a local model's score is sample noise
* [mini-sql-bench](mini-sql-bench/) - one-task smoke harness on mini-swe-agent: drives a Docker-isolated SQLite query task to verify the agent loop works against any model provider
* [logit-kld](logit-kld/) - logit collection for cross-model KL divergence: greedy continuation with per-position top-K logits + log-sum-exp normalizer, raw token ids as the interface to framework-agnostic rescoring
* [nano-glm](nano-glm/) - minimal CPU-only inference on bare ggml for two architectures (GLM-5.2 and DeepSeek-V4-Flash), with the routed experts optionally served by a separate backend over TCP: loader, KV cache, trunk graph and greedy loop with no llama.cpp framework layer, gated bit-identical against llama.cpp over a 6-prompt corpus
* [checksums](checksums/) - SHA-256 manifests for the models everything here measures against, plus the tools to localize corruption when a copy goes wrong
* [moe-offload](moe-offload/) - cross-platform (Vulkan) measurement of what a GPU charges to run MoE routed experts while the trunk stays on CPU: per-phase dispatch/transfer/fence costs, macOS MoltenVK vs Windows AMD driver
* [moe-serv](moe-serv/) - a ggml backend, loaded into unmodified llama.cpp via `GGML_BACKEND_PATH`, that takes ownership of the routed expert weights and computes the whole MoE block — so the experts can be tuned or moved elsewhere without a trunk of our own
* [vk-latency](vk-latency/) - standalone raw-Vulkan probe of the submission-latency floor (null shader, TP-shaped ladder, calibrated timestamps) that decomposed moe-serv's per-call border into launch/signal/cache-eviction line items
* [hip-moe](hip-moe/) - the moe-serv kernels rerun on Linux/ROCm, same four Vega II dies: HIP ports of the 2-pass MXFP4 vecmat and TP block plus null-kernel latency floors — compute at parity with Vulkan, launch/sync floors 5-7x cheaper
* [apple-silicon-moe](apple-silicon-moe/) - the hip-moe study replicated on an M2 Ultra: one V4-Pro MoE layer through Metal vs CPU (NEON repack), machine ceilings measured separately, and GPU+CPU concurrent streaming over unified memory — ~15% mutual tax, 568 GB/s combined
* [ds-completion](ds-completion/) - DeepSeek-V4.1-Flash inference written for this Mac Pro (4 Vega II dies, 755 GB RAM): the official reference run on CPU as the gate, its own exact fp8 GPU runtime, routed experts split between the four dies and an exact AVX-512 CPU kernel with an adaptive expert cache, and speculative decoding with the model's DSpark draft, every output byte-identical to plain greedy decoding; today's speeds in the status of its README, the work step by step in its docs/steps.md
* [gpu-page-tables](gpu-page-tables/) - what `hipHostRegister` costs in GPU memory on the four Vega II dies and who can see it: page tables of 0.004 to 2 MiB per registered GiB by how the host pages lie in physical memory, on every card, uncounted by `hipMemGetInfo`; a probe and its measurements up to 512 GiB
* [gpu-row-stride](gpu-row-stride/) - why a GPU kernel reads matrix rows a multiple of 4096 bytes apart several times slower than rows 64 bytes further apart (the effect ds-completion pads against): a standalone probe, sweeps of stride, shape and start, and rocprofv3 counters on a Vega II die; 9.6 times at 4096, 47 times at 65536, with no more bytes read or cache misses, and the cause still open
* [gpu-copy-engine](gpu-copy-engine/) - two HIP streams that share nothing, and one's copy waits for the other's: which copy engine a stream gets depends on the order of the streams' first copies; a half-minute demo on a Vega II die (0.1 ms against 50), and the cause as read in HIP's source
