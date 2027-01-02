# Design documents: Modelwright (Universal Visual ML Development Platform)

This folder holds the analysis and design for evolving this repository, today an LLM pipeline platform, into the platform described in [00-spec.md](00-spec.md).

| # | Document | Spec deliverable |
|---|---|---|
| 00 | [Specification](00-spec.md) | Original idea |
| 01 | [Audit of the current system](01-audit.md) | What is done and what is not |
| D01 | [Product scope and requirements](d01-product-scope-and-requirements.md) | 1 |
| D02 | [User personas and primary workflows](d02-personas-and-workflows.md) | 2 |
| D03 | [Detailed feature breakdown](d03-feature-breakdown.md) | 3 |
| D04 | [Competing platforms and their limitations](d04-competitive-landscape.md) | 4 |
| D05 | [Technical feasibility assessment](d05-technical-feasibility.md) | 5 |
| D06 | [High-level architecture](d06-high-level-architecture.md) | 6 |
| D07 | [Detailed module architecture](d07-module-architecture.md) | 7 |
| D08 | [Technologies and frameworks](d08-technology-choices.md) | 8 |
| D09 | [Computational graph and intermediate representation](d09-graph-ir.md) | 9, plus module C (validation) |
| D10 | [Visual editor design and interaction model](d10-visual-editor.md) | 10 |
| D11 | [Data pipeline architecture](d11-data-pipeline-architecture.md) | 11 |
| D12 | [Code generation and synchronization](d12-codegen-and-sync.md) | 12 |
| D13 | [Training execution architecture](d13-training-execution.md) | 13 |
| D14 | [Distributed compute orchestration](d14-distributed-orchestration.md) | 14 |
| D15 | [Resource scheduling and failure recovery](d15-scheduling-and-recovery.md) | 15 |
| D16 | [Data storage and experiment management](d16-storage-and-experiments.md) | 16 |
| D17 | [Security and isolation for user code](d17-security-and-isolation.md) | 17 |
| D18 | [API and plugin architecture](d18-api-and-plugins.md) | 18 |
| D19 | [MVP scope and roadmap](d19-mvp-and-roadmap.md) | 19 |
| D20 | [Technical challenges, risks and open research questions](d20-risks-and-research.md) | 20 |
| D21 | [Screen API contracts](d21-screen-api-contracts.md) | API per proposed screen; planned endpoints answer 501 |
| D22 | [Versioning, recipes over pipelines, and how the screens connect](d22-versioning-and-connections.md) | Built (ISS-0359): recipes with per-stage and per-step entries, per-step fingerprints, artifact contracts and compatibility, screen links |
| D23 | [Compute nodes, workers and how steps and projects use them](d23-compute-nodes-and-workers.md) | Draft: nodes and compute units, node agent, runtimes (process, Docker, Kubernetes, auto), step routing, engines, project parallelism and isolation |
| D24 | [Image-text data and vision-language model training](d24-vision-language-models.md) | Design: image-caption datasets (Hub and scraped), the `image_text` format, LoRA fine-tuning of a pretrained VLM, serving and evaluation, phases |
| D25 | [Data generation](d25-data-generation.md) | Design: a Data generators screen and `generator` source step; generating custom training data per modality, LLM backends, the verifier chain (validity, diversity, fidelity, utility), provenance and split safety, phases |
| D26 | [Model serving](d26-model-serving.md) | Design: live deployment logs (startup log, then container output), per-user API keys, rate limits and throttling in the shared serving layer, stored inputs, GPU images, Stop and Start, a runtime registry with vLLM, an OpenAI-compatible API and one request and error shape, and Try it with the project's datasets |
| D27 | [Core and plugins](d27-core-and-plugins.md) | Design: what stays in `modelwright-core` (the whole loop for tables, text and pictures, and the extension points) and what becomes a plugin (domains, data, compute, team features), the plugin kinds and viewers the core must add, compatibility, and the order of the moves |
| D28 | [Machine detail](d28-machine-detail.md) | Phases 1–2 built: a page per machine with its current jobs, workers (state, restarts, actions), reachability checks, usage and step history; `GET /compute/machines/{id}`, placement columns on `pipeline_steps`; the on-demand worker log tail (phase 3) is not built |
| D29 | [One pipeline for any model](d29-one-model-contract.md) | Design for review: components that declare the typed values they take and give, checked by shape and meaning, run by one trainer, evaluator and server; the order the existing trainers move (ISS-0729) |
| D30 | [Production roadmap](d30-production-roadmap.md) | Proposal for review: what is missing for large-scale use, in order (security and data safety, surviving failures, size and load, operation, extensibility) |
| D31 | [Models from components](d31-models-from-components.md) | Every saved model (language, graph, estimator, vision-language) described by its components: one manifest reader, one loader, old folders still load (ISS-0729) |
| — | [Issues](ISSUES.md) | Bugs, mismatches, gaps and debt (`ISS-NNNN`) |
| — | [TODO](https://github.com/ChethanPutran/modelwright/blob/main/TODO.md) | Planned work that is not a defect |

## Conventions

- **Decisions:** every major decision lists the alternatives, the trade-offs and a recommendation.
- **Difficulty:** each capability is labelled as one of:
  - **Straightforward**: known techniques and libraries exist.
  - **Substantial engineering**: known how, but large.
  - **Research**: open problem; feasibility is uncertain.
- **Starting point:** documents start from the current code (see the audit) and say what is reused, changed or replaced.
- **Status:** all documents are drafts for review. Nothing in them is implemented unless the audit says so.
