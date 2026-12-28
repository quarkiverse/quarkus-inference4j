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

import java.util.Optional;

import io.quarkus.runtime.annotations.ConfigPhase;
import io.quarkus.runtime.annotations.ConfigRoot;
import io.smallrye.config.ConfigMapping;
import io.smallrye.config.WithDefault;

/**
 * Build-time configuration for the Inference4j extension.
 *
 * <p>
 * Task enablement is fixed at build time so disabled tasks register no CDI beans and are eliminated
 * from native images.
 */
@ConfigMapping(prefix = "quarkus.inference4j")
@ConfigRoot(phase = ConfigPhase.BUILD_AND_RUN_TIME_FIXED)
public interface Inference4jBuildTimeConfig {

    /**
     * Eagerly initialize enabled task beans on application startup instead of waiting for first use.
     */
    @WithDefault("false")
    boolean warmup();

    /**
     * NLP task build-time configuration.
     */
    NlpBuildConfig nlp();

    /**
     * Audio task build-time configuration.
     */
    AudioBuildConfig audio();

    /**
     * Vision task build-time configuration.
     */
    VisionBuildConfig vision();

    /**
     * GraalVM Native Image build-time configuration.
     */
    NativeImageBuildConfig nativeImage();

    /**
     * SmallRye Health readiness check configuration.
     */
    HealthBuildConfig health();

    /**
     * Micrometer metrics configuration.
     */
    MetricsBuildConfig metrics();

    /**
     * Standalone model cache dashboard configuration.
     */
    DashboardBuildConfig dashboard();

    interface TaskToggle {

        /**
         * Register a CDI bean for this task when {@code true}.
         */
        @WithDefault("false")
        boolean enabled();

        /**
         * Override global {@code quarkus.inference4j.warmup} for this task.
         */
        Optional<Boolean> warmup();
    }

    interface NlpBuildConfig {

        /**
         * Text classification task ({@code TextClassifier}).
         */
        TaskToggle textClassifier();

        /**
         * Text embedding task ({@code TextEmbedder}).
         */
        TaskToggle textEmbedder();

        /**
         * Search reranking task ({@code SearchReranker}).
         */
        TaskToggle searchReranker();

        /**
         * Named entity recognition task ({@code NamedEntityRecognizer}).
         */
        TaskToggle namedEntityRecognizer();

        /**
         * Prompt-injection detection task ({@code PromptInjectionDetector}).
         */
        TaskToggle promptInjectionDetector();

        /**
         * Zero-shot named entity recognition task ({@code ZeroShotEntityRecognizer}).
         */
        TaskToggle zeroShotEntityRecognizer();

        /**
         * Structured zero-shot decision task ({@code DecisionModel}).
         */
        TaskToggle decisionModel();
    }

    interface AudioBuildConfig {

        /**
         * Speech recognition task ({@code SpeechRecognizer}).
         */
        TaskToggle speechRecognizer();

        /**
         * Voice activity detection task ({@code VoiceActivityDetector}).
         */
        TaskToggle vad();

        /**
         * Text-to-speech synthesis task ({@code SpeechSynthesizer} and shared {@code Phonemizer}).
         */
        TaskToggle speechSynthesizer();
    }

    interface VisionBuildConfig {

        /**
         * Image classification task ({@code ImageClassifier}).
         */
        TaskToggle imageClassifier();

        /**
         * Object detection task ({@code ObjectDetector}).
         */
        TaskToggle objectDetector();

        /**
         * Human pose detection task ({@code PoseDetector}).
         */
        TaskToggle poseDetector();

        /**
         * Scene text detection task ({@code TextDetector}).
         */
        TaskToggle textDetector();
    }

    interface NativeImageBuildConfig {

        /**
         * Override the auto-detected ONNX Runtime native library platform directory (for example,
         * {@code linux-x64}, {@code linux-aarch64}, {@code osx-aarch64}, or {@code win-x64}).
         */
        Optional<String> platform();
    }

    interface HealthBuildConfig {

        /**
         * Register the {@code inference4j} SmallRye Health readiness check when SmallRye Health is present.
         */
        @WithDefault("true")
        boolean enabled();
    }

    interface MetricsBuildConfig {

        /**
         * Register a Micrometer-backed {@code RouterMetrics} bean when Micrometer is present. When disabled
         * (or when Micrometer is absent), a no-op {@code RouterMetrics} bean is registered instead.
         */
        @WithDefault("true")
        boolean enabled();
    }

    interface DashboardBuildConfig {

        /**
         * Serve the standalone model cache dashboard and JSON API under {@code /q/<path>}.
         */
        @WithDefault("false")
        boolean enabled();

        /**
         * Non-application endpoint sub-path for the dashboard (served at {@code /q/inference4j} by default).
         */
        @WithDefault("inference4j")
        String path();
    }
}
