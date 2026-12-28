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
package io.quarkiverse.inference4j.runtime.config;

import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Optional;

import io.quarkus.runtime.annotations.ConfigPhase;
import io.quarkus.runtime.annotations.ConfigRoot;
import io.smallrye.config.ConfigMapping;
import io.smallrye.config.WithDefault;

/**
 * Runtime configuration for the Inference4j extension.
 */
@ConfigMapping(prefix = "quarkus.inference4j")
@ConfigRoot(phase = ConfigPhase.RUN_TIME)
public interface Inference4jRuntimeConfig {

    /**
     * Local model cache directory. When unset, falls back to {@code inference4j.cache.dir} /
     * {@code INFERENCE4J_CACHE_DIR} ({@code ~/.cache/inference4j} by default).
     */
    Optional<Path> cacheDir();

    /**
     * Disable remote Hugging Face Hub access when {@code true}. When unset, falls back to
     * {@code inference4j.offline} / {@code INFERENCE4J_OFFLINE}.
     */
    Optional<Boolean> offline();

    /**
     * Directory for pre-extracted ONNX Runtime native libraries (sets {@code onnxruntime.native.path}
     * if not already set). Useful in containers where {@code /tmp} is mounted {@code noexec}.
     */
    Optional<Path> nativeLibraryPath();

    /**
     * NLP task runtime configuration.
     */
    NlpRuntimeConfig nlp();

    /**
     * Audio task runtime configuration.
     */
    AudioRuntimeConfig audio();

    /**
     * Vision task runtime configuration.
     */
    VisionRuntimeConfig vision();

    /**
     * SmallRye Health readiness check runtime configuration.
     */
    HealthRuntimeConfig health();

    /**
     * Standalone model cache dashboard runtime configuration.
     */
    DashboardRuntimeConfig dashboard();

    interface TaskModelConfig {

        /**
         * Hugging Face repository ID or local model identifier.
         */
        Optional<String> modelId();
    }

    interface NlpRuntimeConfig {

        /**
         * Text classifier configuration.
         */
        TaskModelConfig textClassifier();

        /**
         * Text embedder configuration. {@code model-id} is required when enabled.
         */
        TaskModelConfig textEmbedder();

        /**
         * Search reranker configuration.
         */
        SearchRerankerConfig searchReranker();

        /**
         * Named entity recognizer configuration.
         */
        TaskModelConfig namedEntityRecognizer();

        /**
         * Prompt-injection detector configuration.
         */
        PromptInjectionConfig promptInjectionDetector();

        /**
         * Zero-shot named entity recognizer configuration.
         */
        ZeroShotNerConfig zeroShotEntityRecognizer();

        /**
         * Structured zero-shot decision model configuration.
         */
        DecisionModelConfig decisionModel();
    }

    interface SearchRerankerConfig {

        /**
         * Cross-encoder wrapper family to build.
         */
        @WithDefault("minilm")
        RerankerModel model();

        /**
         * Optional override for the chosen model's default Hugging Face repository ID.
         */
        Optional<String> modelId();
    }

    enum RerankerModel {
        MINILM,
        BGE
    }

    interface PromptInjectionConfig {

        /**
         * Optional override for the default prompt-injection model repository ID.
         */
        Optional<String> modelId();

        /**
         * Label name in {@code config.json} {@code id2label} representing malicious input.
         */
        Optional<String> injectionLabel();

        /**
         * Score threshold in {@code [0, 1]} above which input is flagged as an injection.
         */
        Optional<Float> threshold();

        /**
         * Maximum token window length.
         */
        Optional<Integer> maxLength();

        /**
         * Token overlap between consecutive windows for long inputs.
         */
        Optional<Integer> stride();
    }

    interface ZeroShotNerConfig {

        /**
         * GLiNER preset to build.
         */
        @WithDefault("pii")
        GlinerPreset preset();

        /**
         * Optional override for the preset's default Hugging Face repository ID.
         */
        Optional<String> modelId();

        /**
         * Optional override for the preset's default entity labels.
         */
        Optional<List<String>> labels();

        /**
         * Score threshold in {@code [0, 1)}.
         */
        Optional<Float> threshold();

        /**
         * Allow a single span to carry multiple labels when {@code true}.
         */
        Optional<Boolean> multiLabel();

        /**
         * Word overlap between consecutive windows for long inputs.
         */
        Optional<Integer> stride();
    }

    enum GlinerPreset {
        PII,
        SMALL
    }

    interface DecisionModelConfig {

        /**
         * Optional override for the default decision model repository ID ({@code inference4j/gliclass-v4-edge}).
         */
        Optional<String> modelId();

        /**
         * Maximum token sequence length (defaults to {@code 2048}).
         */
        Optional<Integer> maxLength();

        /**
         * Probability threshold in {@code [0, 1]} for {@code YesNoAnswer.value()} (defaults to {@code 0.5}).
         */
        Optional<Float> yesNoThreshold();
    }

    interface AudioRuntimeConfig {

        /**
         * Speech recognizer configuration.
         */
        TaskModelConfig speechRecognizer();

        /**
         * Voice activity detector configuration.
         */
        TaskModelConfig vad();

        /**
         * Speech synthesizer configuration.
         */
        SpeechSynthesizerConfig speechSynthesizer();
    }

    interface SpeechSynthesizerConfig {

        /**
         * Text-to-speech synthesizer family to build.
         */
        @WithDefault("kitten")
        TtsModel model();

        /**
         * Optional override for the chosen model's default Hugging Face repository ID.
         */
        Optional<String> modelId();

        /**
         * Optional default voice ID or name.
         */
        Optional<String> voice();

        /**
         * Optional default speaking speed multiplier.
         */
        Optional<Float> speed();

        /**
         * Optional maximum phonemes per synthesis chunk.
         */
        Optional<Integer> maxChunkPhonemes();
    }

    enum TtsModel {
        KITTEN,
        KOKORO
    }

    interface VisionRuntimeConfig {

        /**
         * Image classifier configuration.
         */
        TaskModelConfig imageClassifier();

        /**
         * Object detector configuration.
         */
        ObjectDetectorConfig objectDetector();

        /**
         * Human pose detector configuration.
         */
        PoseDetectorConfig poseDetector();

        /**
         * Scene text detector configuration.
         */
        TaskModelConfig textDetector();
    }

    interface ObjectDetectorConfig {

        /**
         * Object detector architecture wrapper family to build.
         */
        @WithDefault("detr")
        DetectorArchitecture architecture();

        /**
         * Optional override for the chosen architecture's default Hugging Face repository ID.
         */
        Optional<String> modelId();
    }

    enum DetectorArchitecture {
        DETR,
        YOLOV8,
        YOLO26
    }

    interface PoseDetectorConfig {

        /**
         * Optional override for the default RTMO pose detector repository ID.
         */
        Optional<String> modelId();

        /**
         * Minimum person confidence score for returned poses.
         */
        Optional<Float> confidenceThreshold();
    }

    interface HealthRuntimeConfig {

        /**
         * How long the local {@code ModelCache.list()} snapshot used by readiness checks is reused.
         */
        @WithDefault("10s")
        Duration modelCacheTtl();
    }

    interface DashboardRuntimeConfig {

        /**
         * Keep the dashboard read-only when {@code true}; write endpoints answer {@code 403}. Set to
         * {@code false} to allow updating, evicting, and pruning cached models.
         */
        @WithDefault("true")
        boolean readOnly();
    }
}
