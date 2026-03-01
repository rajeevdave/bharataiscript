# BharatAI Script 🇮🇳
### भारतAI स्क्रिप्ट — Enterprise AI-Native Scripting Language

> **AI is not a library. AI is the language itself.**

BharatAI Script (BAS) is an enterprise-grade scripting language where AI inference, agent orchestration, and human approval are first-class syntax — not framework patterns.

---

## Quick Start

```bash
# Install
pip install -e .

# Run a script
bharat run examples/hello.bai

# Type-check only
bharat check examples/sentiment_pipeline.bai

# View AST
bharat ast examples/hello.bai

# View token stream
bharat tokens examples/hello.bai
```

---

## Language at a Glance

```bas
// Schema declaration
schema SentimentResult {
    bhaavana:     Vakya  in ["sakaratmak", "nakaratmak", "tatsthra"],
    vishwas_star: Dasha  in 0.0..1.0,
    mukhya_bindu: Suchi<Vakya>  min_length 1
}

// Agent definition
agent SentimentAgent {
    rol:        "Expert Sentiment Analyst"
    model:      "claude-sonnet-4"
    schema_out: SentimentResult
}

// AI block with schema validation + injection protection
kaam analyze(text: Vakya) -> SentimentResult {
    ai vishleshan {
        model:             "claude-sonnet-4"
        provider:          anthropic
        prompt:            "Analyze: {text}"
        schema:            SentimentResult
        inject_protection: sakht
        bind:              { text: text }
    }
    wapas karo vishleshan()
}

// Human-in-loop approval
kaam mukhya() {
    result = karo analyze("Product bahut accha hai!")

    yadi (result["vishwas_star"] < 0.7) {
        manav_anumodan review {
            message:     "Low confidence — please verify"
            data:        { result: result }
            channel:     slack("#ai-review")
            samay_seema: 2h
            anumodat     { log.info("Approved") }
            asveekar     { log.warn("Rejected") }
        }
    }
}
```

---

## Project Structure

```
bharatai/
├── bharatai/
│   ├── lexer/          # Hand-written lexer, Unicode-aware
│   ├── parser/         # Recursive descent parser
│   ├── ast_nodes/      # Complete typed AST hierarchy
│   ├── compiler/       # Name resolution, schema validation, pipeline
│   ├── runtime/        # Tree-walking interpreter, environment, values
│   ├── ai_backend/     # AI inference abstraction (mock + Anthropic)
│   ├── security/       # Prompt injection scanner, secret handles
│   ├── telemetry/      # OpenTelemetry-compatible event collection
│   └── cli/            # bharat CLI: run | check | ast | tokens
├── examples/
│   ├── hello.bai                 # Hello World + basic AI inference
│   ├── sentiment_pipeline.bai    # Confidence-based human routing
│   └── research_workflow.bai     # Multi-agent orchestration
├── tests/
│   └── unit/
│       ├── test_lexer.py
│       ├── test_parser.py
│       ├── test_runtime.py
│       └── test_security.py
└── setup.py
```

---

## Keyword Reference

| Hindi Keyword | Meaning | English Equivalent |
|---|---|---|
| `yadi` | if | if |
| `warna` | else | else |
| `jabtak` | while loop | while |
| `pratyek ... mein` | for each | for x in |
| `karo` | call (async) | await call() |
| `wapas` | return | return |
| `todna` | break | break |
| `kaam` | function | def/func |
| `sambhaal` | try | try |
| `pakad` | catch | catch |
| `ant_mein` | finally | finally |
| `phenko` | throw | throw/raise |
| `milaan` | match | match/switch |
| `manav_anumodan` | human approval gate | — |
| `aao ... se naam_sthan` | import from namespace | import from |

| Type Keyword | Meaning |
|---|---|
| `Vakya` | String |
| `Sankhya` | Integer |
| `Dasha` | Float |
| `Bool` | Boolean |
| `Suchi<T>` | List\<T\> |
| `Naksha<K,V>` | Map\<K,V\> |
| `Vikalp<T>` | Optional\<T\> |
| `Parinam<T,E>` | Result\<T,E\> |

---

## Running Tests

```bash
cd bharatai
python -m pytest tests/ -v
# or
python tests/run_all.py
```

---

## Using Real Anthropic API

```bash
export ANTHROPIC_API_KEY=your_key_here
bharat run examples/sentiment_pipeline.bai --real
```

---

## Roadmap

| Phase | Target | Focus |
|---|---|---|
| v0.1 (current) | MVP | Lexer, Parser, Interpreter, Mock AI, CLI |
| v0.2 | +2 months | Full agent runtime, Slack approval channel |
| v0.3 | +4 months | MCP tool integration, capability sandbox |
| v0.4 | +6 months | Full type system, LSP/VSCode plugin |
| v1.0 | +12 months | WASM runtime, production hardening |

---

*BharatAI Script — भारत की AI भाषा*
