# Quarkus Inference4j

Quarkus extension for [inference4j](https://github.com/inference4j/inference4j) — run local ONNX ML models (NLP, audio, and vision) directly inside Quarkus applications with lazy CDI beans, optional warmup, clean shutdown, and GraalVM/Mandrel Native Image support.

## Coordinates

```xml
<dependencyManagement>
    <dependencies>
        <dependency>
            <groupId>io.quarkiverse.inference4j</groupId>
            <artifactId>quarkus-inference4j-bom</artifactId>
            <version>1.0.0-SNAPSHOT</version>
            <type>pom</type>
            <scope>import</scope>
        </dependency>
    </dependencies>
</dependencyManagement>

<dependencies>
    <dependency>
        <groupId>io.quarkiverse.inference4j</groupId>
        <artifactId>quarkus-inference4j</artifactId>
    </dependency>
</dependencies>
```

The BOM pins `com.microsoft.onnxruntime:onnxruntime:1.32.0` alongside `inference4j`.

## Configuration

Every task is opt-in and lazy by default (models load on first use unless `warmup=true`):

```properties
quarkus.inference4j.cache-dir=/var/cache/inference4j
quarkus.inference4j.offline=false
quarkus.inference4j.warmup=false

# NLP
quarkus.inference4j.nlp.text-classifier.enabled=true
quarkus.inference4j.nlp.text-embedder.enabled=true
quarkus.inference4j.nlp.text-embedder.model-id=inference4j/all-MiniLM-L6-v2
quarkus.inference4j.nlp.search-reranker.enabled=true
quarkus.inference4j.nlp.search-reranker.model=minilm
quarkus.inference4j.nlp.named-entity-recognizer.enabled=true
quarkus.inference4j.nlp.prompt-injection-detector.enabled=true
quarkus.inference4j.nlp.zero-shot-entity-recognizer.enabled=true
quarkus.inference4j.nlp.zero-shot-entity-recognizer.preset=pii
quarkus.inference4j.nlp.decision-model.enabled=true

# Audio
quarkus.inference4j.audio.speech-recognizer.enabled=true
quarkus.inference4j.audio.vad.enabled=true
quarkus.inference4j.audio.speech-synthesizer.enabled=true
quarkus.inference4j.audio.speech-synthesizer.model=kitten

# Vision (requires io.quarkus:quarkus-awt in native builds)
quarkus.inference4j.vision.image-classifier.enabled=true
quarkus.inference4j.vision.object-detector.enabled=true
quarkus.inference4j.vision.object-detector.architecture=detr
quarkus.inference4j.vision.pose-detector.enabled=true
quarkus.inference4j.vision.pose-detector.confidence-threshold=0.5
quarkus.inference4j.vision.text-detector.enabled=true

# Observability & Management UI (optional extensions: quarkus-smallrye-health, quarkus-micrometer, quarkus-vertx-http)
quarkus.inference4j.health.enabled=true
quarkus.inference4j.health.model-cache-ttl=10s
quarkus.inference4j.metrics.enabled=true
quarkus.inference4j.dashboard.enabled=false
quarkus.inference4j.dashboard.path=inference4j
quarkus.inference4j.dashboard.read-only=true
```

## GraalVM / Mandrel Native Image

- **NLP & Audio** work out of the box on `quay.io/quarkus/ubi9-quarkus-micro-image:2.0` (no `java.desktop` or `quarkus-awt` required).
- **Vision** requires `io.quarkus:quarkus-awt` (validated at build time for native builds) and container packages `freetype`, `fontconfig`, `expat`, and `libstdc++` (for example, on `registry.access.redhat.com/ubi9/ubi-minimal:9.9`). The runtime container must also copy Quarkus-generated `target/*.so` libraries into `/work/` and pass `-Djava.library.path=/work`.
- **Native library filtering:** only the target platform's ONNX Runtime libraries (`ai/onnxruntime/native/<platform>/*`) are embedded, excluding macOS `.dSYM` bundles. Override auto-detection with `quarkus.inference4j.native-image.platform` (e.g., `linux-x64`, `linux-aarch64`, `osx-aarch64`, `win-x64`).
- **Read-only / `noexec` `/tmp`:** set `quarkus.inference4j.native-library-path` to a writable executable directory (maps to `onnxruntime.native.path`).

```bash
# Container-based native build and integration tests using Mandrel in Docker:
mvn verify -Dnative -Dquarkus.native.container-build=true -Dquarkus.container-image.build=true -Dno-format
```

## Optional Modules

### `quarkus-inference4j-langchain4j`

Integrates local ONNX guardrails, PII redaction, embeddings, reranking, and document parsers with `quarkus-langchain4j`:

```xml
<dependency>
    <groupId>io.quarkiverse.inference4j</groupId>
    <artifactId>quarkus-inference4j-langchain4j</artifactId>
</dependency>
```

Import `quarkus-inference4j-bom` **before** `quarkus-langchain4j-bom` so `onnxruntime` stays at `1.32.0` (the deployment processor fails the build if an older version is resolved, e.g., via `quarkus-langchain4j-easy-rag`).

When pairing with another `quarkus-langchain4j` provider (for example, OpenAI for chat), select Inference4j explicitly with `quarkus.langchain4j.embedding-model.provider=inference4j` (or `scoring-model.provider=inference4j` / `chat-model.provider=inference4j`).

```properties
quarkus.inference4j.nlp.prompt-injection-detector.enabled=true
quarkus.inference4j.langchain4j.prompt-injection-guardrail.enabled=true

quarkus.inference4j.nlp.search-reranker.enabled=true
quarkus.inference4j.langchain4j.scoring-model.enabled=true

quarkus.inference4j.nlp.zero-shot-entity-recognizer.enabled=true
quarkus.inference4j.langchain4j.pii-redactor.enabled=true
quarkus.inference4j.langchain4j.pii-redactor.keep-patterns=LB-\\d{4}

quarkus.inference4j.langchain4j.embedding-model.enabled=true
quarkus.inference4j.langchain4j.embedding-model.model-id=inference4j/all-MiniLM-L6-v2
# Optional @ModelName("local") CDI qualifier (omit for an unqualified default EmbeddingModel bean):
quarkus.inference4j.langchain4j.embedding-model.model-name=local
# Optional response metadata model name (defaults to model-id):
quarkus.inference4j.langchain4j.embedding-model.response-model-name=inference4j/all-MiniLM-L6-v2

quarkus.inference4j.audio.speech-recognizer.enabled=true
quarkus.inference4j.langchain4j.audio-document-parser.enabled=true
# OCR parsing uses ImageIO/AWT; add io.quarkus:quarkus-awt (plus freetype/fontconfig/expat/libstdc++) for native builds:
quarkus.inference4j.langchain4j.ocr-document-parser.enabled=true
```

Use `Inference4jPromptInjectionGuardrail` directly on `@RegisterAiService`:

```java
@RegisterAiService
public interface Assistant {
    @InputGuardrails(Inference4jPromptInjectionGuardrail.class)
    String chat(@UserMessage String message);
}
```

### `quarkus-inference4j-genai` (JVM-only in v1)

Runs local generative ONNX models (`TextGenerator`, `VisionLanguageModel`, `WhisperSpeechModel`) in JVM mode:

```xml
<dependency>
    <groupId>io.quarkiverse.inference4j</groupId>
    <artifactId>quarkus-inference4j-genai</artifactId>
</dependency>
```

```properties
quarkus.inference4j.genai.text-generator.enabled=true
quarkus.inference4j.genai.text-generator.model=phi-3-mini
quarkus.inference4j.genai.vision-language.enabled=true
quarkus.inference4j.genai.vision-language.model=phi-3.5-vision
quarkus.inference4j.genai.whisper.enabled=true
quarkus.inference4j.genai.whisper.model-id=inference4j/whisper-small-genai
```

Native builds fail fast when any `quarkus.inference4j.genai.*` task is enabled. Enabling `whisper` alongside `quarkus.inference4j.audio.speech-recognizer` also fails fast to prevent an ambiguous `SpeechRecognizer`. Note that `whisper` uses the CDI `ModelSource` bean, whereas `text-generator` and `vision-language` presets currently use `HuggingFaceModelSource.defaultInstance()` (configured via `inference4j.cache.dir` / `INFERENCE4J_CACHE_DIR` and `inference4j.offline` / `INFERENCE4J_OFFLINE`). Enabling `quarkus.inference4j.langchain4j.chat-model` requires `quarkus.inference4j.genai.text-generator.enabled=true` (or a custom `TextGenerator` bean).

## Building

Targets Quarkus 3.40 LTS and Java 17+.

```bash
# Publish inference4j snapshot locally while building against post-0.15.0 main:
../inference4j/gradlew -p ../inference4j publishToMavenLocal -Pversion=0.15.1-SNAPSHOT

# Build, verify formatting, and run tests:
mvn verify -Dno-format
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
