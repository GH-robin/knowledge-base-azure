# knowledge-base-azure

An internal-knowledge RAG system on Azure that answers employee questions with citations, restricted to the documents of the user's own department. It is built for **near-zero fixed cost**, **keyless authentication end to end**, and **measured answer quality**.

Everything — search definitions, app settings, deployments and evaluation — runs from this repository through GitHub Actions. No local tooling was used: the Azure portal, Cloud Shell and github.dev only.

> Personal project, rebuilt in October 2026 for cost optimisation and to verify the latest Azure services. The same system redesigned for AWS: [knowledge-base-aws](https://github.com/GH-robin/knowledge-base-aws).

---

## Highlights

| | |
|---|---|
| **Cost** | Fixed costs are only AI Search index storage and ACR Basic (~$5/month). Search, Functions, APIM and Container Apps all scale to zero. |
| **Security** | No keys or GitHub secrets: GitHub OIDC → managed identity, managed identities between services, Entra ID for users. Department filtering cannot be spoofed or bypassed (verified). |
| **Quality** | 21-question evaluation set with `azure-ai-evaluation` + rule-based checks. Prompt v1 → v3: completeness **3.86 → 4.27**, refusals with stray citations **12 → 0**, groundedness held at **4.98 / 5**. |
| **Multilingual** | Japanese and English documents in one index, with keyword search working in both languages. |

---

## Architecture

```mermaid
flowchart TB
    user["User (browser)"] -->|"Entra ID sign-in"| ui["Streamlit UI<br/>Container Apps (min 0 / max 1)"]
    ui -->|"User access token + subscription key"| apim

    subgraph apim["API Management (Consumption)"]
        p["validate-jwt → rate-limit → department header from JWT claims<br/>→ managed-identity token to backend"]
    end

    apim --> func["Query Functions (Flex Consumption)<br/>Easy Auth: APIM identity only"]
    func -->|"Hybrid search, filter: own dept + general"| search["Azure AI Search (Serverless)"]
    func -->|"Answer with citations"| router["Model Router (cost mode)<br/>gpt-5.4-mini / gpt-5.4"]

    docs["Document upload<br/>Blob Storage (dept folders)"] -->|"Event Grid"| meta["Metadata Functions<br/>gpt-5.4-mini: category / tags / summary"]
    meta --> docs
    docs -->|"Indexer: split → embed (text-embedding-3-small)"| search

    gh["GitHub Actions (OIDC)"] -.->|"deploy search, functions, APIM, UI, models;<br/>run evaluations"| apim
```

**Ingestion:** a document uploaded to a department folder triggers a Function that extracts text and generates `category`, `tags` and a Japanese summary with structured output. The AI Search indexer splits, embeds and projects one chunk per index document.

**Query:** APIM validates the user's token and sets the department from JWT claims, overwriting any client header. The Function runs a hybrid (keyword + vector) search filtered to the user's department and `general`, then asks Model Router for an answer that cites its sources.

---

## Key design decisions

| Decision | Trade-off and how it was handled |
|---|---|
| **AI Search Serverless** instead of Basic (~$74/month always-on) | No SLA, no tier migration, 300 MB vector limit. All definitions are JSON in Git so the service can be recreated at any time. |
| **text-embedding-3-small + int8 scalar quantisation** | Fits the Serverless vector limit. Lower multilingual quality than 3-large is offset by bilingual keyword fields. |
| **Same text in `chunk_ja` and `chunk_en` fields** (Japanese / English analysers) | Keyword search works for both languages without a paid language-detection skill. Only inverted-index size grows. |
| **APIM Consumption** | No `rate-limit-by-key`, so subscription-level rate limits plus Azure OpenAI TPM caps put a ceiling on cost. |
| **Easy Auth on Functions** plus a header check in code | Defence in depth: the Function cannot be called directly to bypass APIM authentication, rate limits or department assignment. |
| **Vectorisation by the index vectorizer** and search over REST | No embedding calls in app code. Compute units per query are read from response headers. |
| **Model Router in cost mode**, limited to two models | Configured over ARM REST, because the portal does not expose routing mode or model subsets. |
| **`[NO_ANSWER]` marker handled in code** | Prompt instructions alone did not stop citations on refusals (12 → 3). Having the model emit a marker that code acts on brought it to 0. |

---

## Evaluation

`eval/run_eval.py` calls the Query Function directly, so it can choose any department, with retrieved context included. It then scores the answers:

- **LLM-judged** (`azure-ai-evaluation` 1.18.5, judge `gpt-5.4` pinned with `OnceCurrentVersionExpired`): groundedness, relevance, retrieval, response completeness
- **Rule-based**: answer vs. refuse, expected source retrieved and cited, no out-of-department documents, no citations on refusals

The dataset has 21 questions: HR (one in English), general, IT, cross-department boundary tests, and out-of-scope questions.

Each version runs **3 times** and is compared on averages. A difference under ±0.2 counts as noise; an A/A rerun of v3 moved by ±0.04 at most. Acceptance criteria are declared before each run, and `eval/compare.py` marks them pass/fail automatically.

| Metric (mean of 3 runs) | v1 | v2 | **v3** |
|---|---|---|---|
| Groundedness | 4.94 | 4.98 | **4.98** |
| Relevance | 4.20 | 4.43 | **4.29** |
| Retrieval | 4.82 | 4.82 | **4.80** |
| Response completeness | 3.86 | 4.25 | **4.27** |
| Refusals with citations (of 12) | 12 | 3 | **0** |
| Out-of-department documents / correct answer-vs-refuse | 0 / 100% | 0 / 100% | **0 / 100%** |
| Avg. tokens per question | 1,953 | 2,120 | 2,149 |

Typical latency is p50 ~2.5 s and p95 ~7.5 s once warm. Cold start from full scale-to-zero is ~10 s, the accepted cost of having no fixed compute.

---

## Repository layout

```
.github/workflows/   deploy-search, deploy-metadata, deploy-query, deploy-apim,
                     deploy-models, deploy-ui, query-test, search-test, evaluate, ...
infra/search/        datasource, index, skillset, indexer (JSON, env placeholders)
infra/apim/          API policy (XML)
infra/aoai/          Model Router deployment
functions/metadata/  Event Grid–triggered metadata generator
functions/query/     /ask endpoint: hybrid search + answer generation
ui/                  Streamlit app, Dockerfile (non-root)
eval/                dataset.jsonl, run_eval.py, compare.py, baselines/
```

## Deployment outline

1. Create a resource group and a user-assigned managed identity. Add a GitHub federated credential (the subject includes the numeric owner and repository IDs) and grant Contributor plus the Search roles at resource-group scope.
2. Create Storage (key access disabled), Azure OpenAI, AI Search (Serverless), the Function Apps, APIM (Consumption) and Container Apps in the portal. Assign the data-plane roles to each resource's system identity.
3. Set repository **variables** (not secrets): client, tenant and subscription IDs, and resource names.
4. Push. The workflows deploy the search definitions, Functions, APIM policy, Model Router and UI. Use `run_indexer` / `reset_indexer` to (re)index.
5. Run `evaluate` with a `label` to record a baseline.

## Lessons worth sharing

- **Intermittent 500s from a preview service:** retry the identical request before debugging the definition. Retries with backoff on 500, 429 and 409 are now built into deployments.
- **Hybrid score as a diagnostic:** with RRF (k = 60), a top score of ~0.0167 means only one retriever matched, while ~0.033 means both did. This is how the missing English keyword matches were found.
- **Zero hits from hybrid search means the filtered population is empty**, because vector search always returns its nearest neighbours. Check the index with `count: true` before suspecting code.
- **Prompts cannot keep secrets out of answers.** RAG shows whatever it retrieves, so secrets belong outside the corpus or behind department scoping.
- **LLM judges vary by ±0.1–0.2 between runs.** Compare averages of several runs, and rely on rule-based metrics for hard pass/fail checks.
