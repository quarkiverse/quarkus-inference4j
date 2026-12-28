/*
 * Copyright 2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.quarkiverse.inference4j.runtime;

import java.util.function.Function;

import io.github.inference4j.audio.KittenSynthesizer;
import io.github.inference4j.audio.KokoroSynthesizer;
import io.github.inference4j.audio.SileroVadDetector;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.audio.Wav2Vec2Recognizer;
import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.metrics.NoOpRouterMetrics;
import io.github.inference4j.metrics.RouterMetrics;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.nlp.BertNerRecognizer;
import io.github.inference4j.nlp.BgeSearchReranker;
import io.github.inference4j.nlp.DebertaPromptInjectionDetector;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.DistilBertTextClassifier;
import io.github.inference4j.nlp.GliclassDecisionModel;
import io.github.inference4j.nlp.GlinerEntityRecognizer;
import io.github.inference4j.nlp.MiniLMSearchReranker;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.SentenceTransformerEmbedder;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.github.inference4j.phonemizer.EnglishPhonemizer;
import io.github.inference4j.phonemizer.Phonemizer;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig.DecisionModelConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig.PromptInjectionConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig.SearchRerankerConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig.SpeechSynthesizerConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jRuntimeConfig.ZeroShotNerConfig;
import io.quarkus.arc.SyntheticCreationalContext;
import io.quarkus.runtime.RuntimeValue;
import io.quarkus.runtime.annotations.Recorder;

/**
 * Runtime recorder supplying synthetic CDI bean factories for Inference4j model sources and task wrappers.
 */
@Recorder
public class Inference4jRecorder {

    static final String DEFAULT_TEXT_CLASSIFIER_MODEL_ID = "inference4j/distilbert-base-uncased-finetuned-sst-2-english";
    static final String DEFAULT_MINILM_RERANKER_MODEL_ID = "inference4j/ms-marco-MiniLM-L-6-v2";
    static final String DEFAULT_BGE_RERANKER_MODEL_ID = "inference4j/bge-reranker-v2-m3";
    static final String DEFAULT_NER_MODEL_ID = "inference4j/distilbert-NER";
    static final String DEFAULT_SPEECH_RECOGNIZER_MODEL_ID = "inference4j/wav2vec2-base-960h";
    static final String DEFAULT_VAD_MODEL_ID = "inference4j/silero-vad";
    static final String DEFAULT_KITTEN_TTS_MODEL_ID = "inference4j/kitten-tts-2-nano-en";
    static final String DEFAULT_KOKORO_TTS_MODEL_ID = "inference4j/kokoro-82m-v1.0";

    private static final String ORT_NATIVE_PATH_PROPERTY = "onnxruntime.native.path";

    private final RuntimeValue<Inference4jRuntimeConfig> runtimeConfig;

    public Inference4jRecorder(RuntimeValue<Inference4jRuntimeConfig> runtimeConfig) {
        this.runtimeConfig = runtimeConfig;
    }

    public void configureNativeLibraryPath() {
        Inference4jRuntimeConfig config = runtimeConfig.getValue();
        config.nativeLibraryPath()
                .filter(path -> !path.toString().isBlank())
                .filter(path -> System.getProperty(ORT_NATIVE_PATH_PROPERTY) == null)
                .ifPresent(path -> System.setProperty(ORT_NATIVE_PATH_PROPERTY, path.toAbsolutePath().toString()));
    }

    public Function<SyntheticCreationalContext<HuggingFaceModelSource>, HuggingFaceModelSource> modelSourceCreator() {
        return ctx -> {
            Inference4jRuntimeConfig config = runtimeConfig.getValue();
            HuggingFaceModelSource.Builder builder = HuggingFaceModelSource.builder();
            config.cacheDir().ifPresent(builder::cacheDir);
            config.offline().ifPresent(builder::offline);
            return builder.build();
        };
    }

    public Function<SyntheticCreationalContext<ModelCache>, ModelCache> modelCacheCreator() {
        return ctx -> ctx.getInjectedReference(HuggingFaceModelSource.class).cache();
    }

    public Function<SyntheticCreationalContext<ModelCacheService>, ModelCacheService> modelCacheServiceCreator() {
        return ctx -> new ModelCacheService(ctx.getInjectedReference(ModelCache.class));
    }

    public Function<SyntheticCreationalContext<RouterMetrics>, RouterMetrics> noOpRouterMetricsCreator() {
        return ctx -> NoOpRouterMetrics.getInstance();
    }

    public Function<SyntheticCreationalContext<TextClassifier>, TextClassifier> textClassifierCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            String modelId = nonBlankOrDefault(
                    runtimeConfig.getValue().nlp().textClassifier().modelId().orElse(null),
                    DEFAULT_TEXT_CLASSIFIER_MODEL_ID);
            return DistilBertTextClassifier.builder()
                    .modelSource(source)
                    .modelId(modelId)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<TextEmbedder>, TextEmbedder> textEmbedderCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            String modelId = runtimeConfig.getValue().nlp().textEmbedder().modelId().orElse(null);
            if (modelId == null || modelId.isBlank()) {
                throw new IllegalStateException(
                        "quarkus.inference4j.nlp.text-embedder.model-id must be configured when text-embedder is enabled");
            }
            return SentenceTransformerEmbedder.builder()
                    .modelSource(source)
                    .modelId(modelId)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<SearchReranker>, SearchReranker> searchRerankerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            SearchRerankerConfig cfg = runtimeConfig.getValue().nlp().searchReranker();
            return switch (cfg.model()) {
                case MINILM -> MiniLMSearchReranker.builder()
                        .modelSource(source)
                        .modelId(nonBlankOrDefault(cfg.modelId().orElse(null), DEFAULT_MINILM_RERANKER_MODEL_ID))
                        .build();
                case BGE -> BgeSearchReranker.builder()
                        .modelSource(source)
                        .modelId(nonBlankOrDefault(cfg.modelId().orElse(null), DEFAULT_BGE_RERANKER_MODEL_ID))
                        .build();
            };
        };
    }

    public Function<SyntheticCreationalContext<NamedEntityRecognizer>, NamedEntityRecognizer> namedEntityRecognizerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            String modelId = nonBlankOrDefault(
                    runtimeConfig.getValue().nlp().namedEntityRecognizer().modelId().orElse(null),
                    DEFAULT_NER_MODEL_ID);
            return BertNerRecognizer.builder()
                    .modelSource(source)
                    .modelId(modelId)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<PromptInjectionDetector>, PromptInjectionDetector> promptInjectionDetectorCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            PromptInjectionConfig cfg = runtimeConfig.getValue().nlp().promptInjectionDetector();
            DebertaPromptInjectionDetector.Builder builder = DebertaPromptInjectionDetector.builder()
                    .modelSource(source);
            cfg.modelId().filter(s -> !s.isBlank()).ifPresent(builder::modelId);
            cfg.injectionLabel().filter(s -> !s.isBlank()).ifPresent(builder::injectionLabel);
            cfg.threshold().ifPresent(builder::threshold);
            cfg.maxLength().ifPresent(builder::maxLength);
            cfg.stride().ifPresent(builder::stride);
            return builder.build();
        };
    }

    public Function<SyntheticCreationalContext<ZeroShotEntityRecognizer>, ZeroShotEntityRecognizer> zeroShotEntityRecognizerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            ZeroShotNerConfig cfg = runtimeConfig.getValue().nlp().zeroShotEntityRecognizer();
            GlinerEntityRecognizer.Builder builder = switch (cfg.preset()) {
                case PII -> GlinerEntityRecognizer.pii();
                case SMALL -> GlinerEntityRecognizer.small();
            };
            builder.modelSource(source);
            cfg.modelId().filter(s -> !s.isBlank()).ifPresent(builder::modelId);
            cfg.labels().filter(l -> !l.isEmpty()).ifPresent(builder::labels);
            cfg.threshold().ifPresent(builder::threshold);
            cfg.multiLabel().ifPresent(builder::multiLabel);
            cfg.stride().ifPresent(builder::stride);
            return builder.build();
        };
    }

    public Function<SyntheticCreationalContext<DecisionModel>, DecisionModel> decisionModelCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            DecisionModelConfig cfg = runtimeConfig.getValue().nlp().decisionModel();
            GliclassDecisionModel.Builder builder = GliclassDecisionModel.builder()
                    .modelSource(source);
            cfg.modelId().filter(s -> !s.isBlank()).ifPresent(builder::modelId);
            cfg.maxLength().ifPresent(builder::maxLength);
            cfg.yesNoThreshold().ifPresent(builder::yesNoThreshold);
            return builder.build();
        };
    }

    public Function<SyntheticCreationalContext<SpeechRecognizer>, SpeechRecognizer> speechRecognizerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            String modelId = nonBlankOrDefault(
                    runtimeConfig.getValue().audio().speechRecognizer().modelId().orElse(null),
                    DEFAULT_SPEECH_RECOGNIZER_MODEL_ID);
            return Wav2Vec2Recognizer.builder()
                    .modelSource(source)
                    .modelId(modelId)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<VoiceActivityDetector>, VoiceActivityDetector> voiceActivityDetectorCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            String modelId = nonBlankOrDefault(
                    runtimeConfig.getValue().audio().vad().modelId().orElse(null),
                    DEFAULT_VAD_MODEL_ID);
            return SileroVadDetector.builder()
                    .modelSource(source)
                    .modelId(modelId)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<Phonemizer>, Phonemizer> phonemizerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            return EnglishPhonemizer.builder()
                    .modelSource(source)
                    .build();
        };
    }

    public Function<SyntheticCreationalContext<SpeechSynthesizer>, SpeechSynthesizer> speechSynthesizerCreator() {
        return ctx -> {
            ModelSource source = ctx.getInjectedReference(ModelSource.class);
            Phonemizer phonemizer = ctx.getInjectedReference(Phonemizer.class);
            SpeechSynthesizerConfig cfg = runtimeConfig.getValue().audio().speechSynthesizer();
            return switch (cfg.model()) {
                case KITTEN -> {
                    KittenSynthesizer.Builder builder = KittenSynthesizer.builder()
                            .modelSource(source)
                            .modelId(nonBlankOrDefault(cfg.modelId().orElse(null), DEFAULT_KITTEN_TTS_MODEL_ID))
                            .phonemizer(phonemizer);
                    cfg.voice().filter(s -> !s.isBlank()).ifPresent(builder::voice);
                    cfg.speed().ifPresent(builder::speed);
                    cfg.maxChunkPhonemes().ifPresent(builder::maxChunkPhonemes);
                    yield builder.build();
                }
                case KOKORO -> {
                    KokoroSynthesizer.Builder builder = KokoroSynthesizer.builder()
                            .modelSource(source)
                            .modelId(nonBlankOrDefault(cfg.modelId().orElse(null), DEFAULT_KOKORO_TTS_MODEL_ID))
                            .phonemizer(phonemizer);
                    cfg.voice().filter(s -> !s.isBlank()).ifPresent(builder::voice);
                    cfg.speed().ifPresent(builder::speed);
                    cfg.maxChunkPhonemes().ifPresent(builder::maxChunkPhonemes);
                    yield builder.build();
                }
            };
        };
    }

    private static String nonBlankOrDefault(String value, String fallback) {
        return (value != null && !value.isBlank()) ? value : fallback;
    }
}
