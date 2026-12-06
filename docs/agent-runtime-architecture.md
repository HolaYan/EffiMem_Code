# Agent runtime architecture

This English guide describes the implemented harness. The original 2026-09-28 design and superseded schedule are recoverable with `git show 67d50ae:docs/harness-design.md`.

## 0. Principles

Separate memory policy from the execution backend and environment. Full-history NoOp must not silently truncate observations. Count the actual outbound request, register environment-produced segments, and distinguish logical prompt tokens from uncached work. Save code, configuration, model, serving, and dataset provenance with each run.

## 1. Datasets

Adapters support AndroTMem replay, MMLongBench-Doc, LongDocURL, XL-DocBench, SlideVQA, and synthetic canaries. Dataset sampling, official scorer paths, and protocol settings are explicit configuration inputs.

## 2. Architecture

The runner loads a dataset adapter and environment, selects an AgentBackend and ContextPolicy, registers observations, and routes reader traffic through the egress proxy. Policies transform the memory view; the environment owns tools and task state; the proxy measures the requests actually sent to vLLM.

### 2.1 Modules and configuration

`vagent/config.py` resolves run YAML plus serve and dataset YAML, then applies overrides. `vagent/runner.py` runs, resumes, scores, and records episodes. `core/backends/` provides minimal and OpenHands implementations. `datasets/` loads tasks; `envs/` implements document tools and replay; `memory/` contains policies; `profiling/` records requests, categories, resources, and comparisons. Pinned third-party evaluator revisions are declared in `vagent/eval/third_party.py` and fetched by `scripts/fetch_third_party.sh`.

## 3. Serving

`scripts/serve_replicas.py` builds vLLM launch commands from serve YAML. Model, tokenizer/processor settings, context limit, image bounds, tool parser, coordinate system, tensor parallelism, and replica ports must match the experiment. Health checks exercise multi-image requests and tool handling. Slurm helpers check server ownership and reset prefix caches between arms to avoid cross-run cache contamination.

## 4. Backends and tools

The runner depends on the backend interface, with ToolSpec definitions translated to the selected backend. The OpenHands adapter integrates the policy as a condenser. Native tool calling and in-context text calling have separate reader settings; parser repair preserves the raw response and records repairs. Consecutive format failures, model errors, context overflow, and task termination remain visible. Synthetic conformance tests compare the backends.

## 5. Environments

### 5.1 Common interface

Environments register text and image segments, expose tool schemas, execute validated actions, and return observations and termination state. Dataset adapters define episode selection and scoring. Predicted actions and reference actions remain distinct.

### 5.2 Document environment

Documents are accessed through search_text, view_pages, crop_region, and answer submission. The agent does not receive all pages implicitly. The explicit `doc_all_pages` policy is a separate protocol reference. Page text, rendered pages, and crops carry provenance for token accounting and in-place replacement.

### 5.3 GUI actions

Action schemas and coordinate conversions live in `core/action_space.py` and the environment. Preserve the reader's declared coordinate convention and the official action matcher. Numeric-string repair is bounded by the declared schema.

### 5.4 AndroTMem replay

The environment advances along recorded reference screens regardless of predicted action. Historical predictions can differ between policies while screens remain fixed. The primary first-FINISH score stops credit at the first FINISH; replay-to-end official scoring remains a separate reference. ASM uses the explicit official protocol policy rather than being silently substituted into the main harness.

### 5.6 Overflow

Full-history overflow is recorded as a failure or termination reason rather than an undisclosed memory optimization. Any truncating policy must be explicitly named and compared under its own configuration.

## 6. Profiling

### 6.1 Call records

Record run/episode/call identifiers, usage category, replica, model, timing, prompt/completion/cached tokens, image counts, per-category segment tokens, ledger error, unmatched content, termination and parsing state. Uncached work is prompt tokens minus cached tokens. Requests and episodes retain enough information for offline analysis.

### 6.2 Prompt ledger and token counters

Register environment content in SegmentRegistry, intercept the outbound request, count every part, and classify it by provenance. Categories include system_prompt, tool_schema, task_instruction, current observations, historical images/text/actions/reasoning/tool results, memory_injected, template_overhead, and unmatched content. Processor and tokenizer settings must agree with serving. Qwen image cost derives from its native grid and merge size; other reader families use their declared processor/counter behavior. Unmatched content must not be hidden inside template overhead.

### 6.3 Validation

Check image matching, unexpected resizing, total-token error, and policy-declared expected content. Canary and fault-injection tests cover changed encoding, resizing, and classification. Identical screenshots require chronological disambiguation. Treat accounting flags as part of result validity, not merely debugging output.

### 6.4 Server resources

MetricsScraper samples replica metrics, including prefix-cache and KV usage. GPU sampling and resource summaries are separate from logical prompt accounting. Resident KV is a shared-server measurement over a task window; it is not task-exclusive allocation.

### 6.5 Outputs

Each run contains a manifest, episode records, call ledger, requests, metrics, predictions and scores, depending on configuration. Resume skips completed episodes. Memory logs support delta encoding and periodic keyframes.

### 6.6 Analysis

Use `profiling.compare` for paired quality/resource comparisons and cluster bootstrap, `profiling.resources` for the declared stopping protocol, and `profiling.dependency` for historical-evidence analysis. Compare like-for-like checkpoints, hardware, serving settings, and subsets.

## 7. Memory interface

Policies consume events and build an ordered context view under a Budget. New memory content must be registered or explicitly declared for the ledger. Shared histories, in-place degradation, thumbnail/pooled tiers, learned planners, and external baselines are separate policy choices registered by `memory/protocol_policies.py`.

## 8. Scheduling

The runner uses bounded per-replica concurrency and sticky replica assignment. Reader traffic goes through the proxy, including separately labeled evaluator, condenser, or rehearsal calls. Keep concurrency fixed within comparisons; record retries and failures. Slurm job orchestration is outside the core runner.

## 9. Current validation

Tests cover configuration, tools, scoring, policies, accounting, backends, training interfaces, and synthetic end-to-end execution. Real-model and GPU checks require their own assets and hardware; passing CPU tests does not establish numerical paper reproduction.
