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
package io.quarkiverse.inference4j.deployment;

import java.util.function.Function;
import java.util.function.Supplier;

import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Singleton;

import org.jboss.jandex.ClassType;
import org.jboss.jandex.DotName;

import io.github.inference4j.Classifier;
import io.github.inference4j.Detector;
import io.github.inference4j.InferenceTask;
import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.dashboard.ModelCacheService;
import io.github.inference4j.metrics.RouterMetrics;
import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelCache;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.github.inference4j.phonemizer.Phonemizer;
import io.github.inference4j.vision.ImageClassifier;
import io.github.inference4j.vision.ObjectDetector;
import io.github.inference4j.vision.PoseDetector;
import io.github.inference4j.vision.TextDetector;
import io.quarkiverse.inference4j.runtime.Inference4jRecorder;
import io.quarkiverse.inference4j.runtime.config.Inference4jBuildTimeConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jBuildTimeConfig.AudioBuildConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jBuildTimeConfig.NlpBuildConfig;
import io.quarkiverse.inference4j.runtime.config.Inference4jBuildTimeConfig.TaskToggle;
import io.quarkiverse.inference4j.runtime.config.Inference4jBuildTimeConfig.VisionBuildConfig;
import io.quarkiverse.inference4j.runtime.vision.Inference4jVisionRecorder;
import io.quarkus.arc.BeanDestroyer;
import io.quarkus.arc.SyntheticCreationalContext;
import io.quarkus.arc.deployment.SyntheticBeanBuildItem;
import io.quarkus.deployment.Capabilities;
import io.quarkus.deployment.Capability;
import io.quarkus.deployment.annotations.BuildProducer;
import io.quarkus.deployment.annotations.BuildStep;
import io.quarkus.deployment.annotations.ExecutionTime;
import io.quarkus.deployment.annotations.Record;
import io.quarkus.deployment.builditem.FeatureBuildItem;
import io.quarkus.smallrye.health.deployment.spi.HealthBuildItem;

/**
 * Build-time processor registering synthetic CDI beans for Inference4j model caching, NLP, audio, and vision tasks.
 */
public class Inference4jProcessor {

    private static final String FEATURE = "inference4j";

    private static final ClassType MODEL_SOURCE_TYPE = ClassType.create(DotName.createSimple(ModelSource.class));
    private static final ClassType HF_MODEL_SOURCE_TYPE = ClassType.create(DotName.createSimple(HuggingFaceModelSource.class));
    private static final ClassType MODEL_CACHE_TYPE = ClassType.create(DotName.createSimple(ModelCache.class));
    private static final ClassType PHONEMIZER_TYPE = ClassType.create(DotName.createSimple(Phonemizer.class));

    @BuildStep
    FeatureBuildItem feature() {
        return new FeatureBuildItem(FEATURE);
    }

    @BuildStep
    void registerHealthCheck(
            Capabilities capabilities,
            Inference4jBuildTimeConfig buildConfig,
            BuildProducer<HealthBuildItem> health) {
        if (capabilities.isPresent(Capability.SMALLRYE_HEALTH)) {
            health.produce(new HealthBuildItem(
                    "io.quarkiverse.inference4j.runtime.health.Inference4jReadinessCheck",
                    buildConfig.health().enabled()));
        }
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void registerNoOpMetrics(
            Capabilities capabilities,
            Inference4jBuildTimeConfig buildConfig,
            Inference4jRecorder recorder,
            BuildProducer<SyntheticBeanBuildItem> beans) {
        if (!capabilities.isPresent(Capability.METRICS) || !buildConfig.metrics().enabled()) {
            beans.produce(SyntheticBeanBuildItem.configure(RouterMetrics.class)
                    .scope(Singleton.class)
                    .defaultBean()
                    .setRuntimeInit()
                    .createWith(recorder.noOpRouterMetricsCreator())
                    .done());
        }
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void configureNativeLibraryPath(Inference4jRecorder recorder) {
        recorder.configureNativeLibraryPath();
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void registerModelCacheBeans(Inference4jRecorder recorder, BuildProducer<SyntheticBeanBuildItem> beans) {
        beans.produce(SyntheticBeanBuildItem.configure(HuggingFaceModelSource.class)
                .addType(ModelSource.class)
                .scope(Singleton.class)
                .defaultBean()
                .setRuntimeInit()
                .createWith(recorder.modelSourceCreator())
                .done());

        beans.produce(SyntheticBeanBuildItem.configure(ModelCache.class)
                .scope(Singleton.class)
                .defaultBean()
                .setRuntimeInit()
                .addInjectionPoint(HF_MODEL_SOURCE_TYPE)
                .createWith(recorder.modelCacheCreator())
                .done());

        beans.produce(SyntheticBeanBuildItem.configure(ModelCacheService.class)
                .scope(Singleton.class)
                .defaultBean()
                .unremovable()
                .setRuntimeInit()
                .addInjectionPoint(MODEL_CACHE_TYPE)
                .createWith(recorder.modelCacheServiceCreator())
                .destroyer(BeanDestroyer.AutoCloseableDestroyer.class)
                .done());
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void registerNlpBeans(
            Inference4jBuildTimeConfig buildConfig,
            Inference4jRecorder recorder,
            BuildProducer<SyntheticBeanBuildItem> beans) {
        NlpBuildConfig nlp = buildConfig.nlp();
        boolean globalWarmup = buildConfig.warmup();

        registerIfEnabled(beans, nlp.textClassifier(), globalWarmup,
                TextClassifier.class, recorder::textClassifierCreator,
                TextClassifier.class, Classifier.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, nlp.textEmbedder(), globalWarmup,
                TextEmbedder.class, recorder::textEmbedderCreator,
                TextEmbedder.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, nlp.searchReranker(), globalWarmup,
                SearchReranker.class, recorder::searchRerankerCreator,
                SearchReranker.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, nlp.namedEntityRecognizer(), globalWarmup,
                NamedEntityRecognizer.class, recorder::namedEntityRecognizerCreator,
                NamedEntityRecognizer.class, InferenceTask.class, AutoCloseable.class);

        // Do not expose TextClassifier here to avoid ambiguous injection when both beans are enabled.
        registerIfEnabled(beans, nlp.promptInjectionDetector(), globalWarmup,
                PromptInjectionDetector.class, recorder::promptInjectionDetectorCreator,
                PromptInjectionDetector.class, AutoCloseable.class);

        // Do not expose NamedEntityRecognizer here to avoid ambiguous injection when both beans are enabled.
        registerIfEnabled(beans, nlp.zeroShotEntityRecognizer(), globalWarmup,
                ZeroShotEntityRecognizer.class, recorder::zeroShotEntityRecognizerCreator,
                ZeroShotEntityRecognizer.class, AutoCloseable.class);

        registerIfEnabled(beans, nlp.decisionModel(), globalWarmup,
                DecisionModel.class, recorder::decisionModelCreator,
                DecisionModel.class, InferenceTask.class, AutoCloseable.class);
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void registerAudioBeans(
            Inference4jBuildTimeConfig buildConfig,
            Inference4jRecorder recorder,
            BuildProducer<SyntheticBeanBuildItem> beans) {
        AudioBuildConfig audio = buildConfig.audio();
        boolean globalWarmup = buildConfig.warmup();

        registerIfEnabled(beans, audio.speechRecognizer(), globalWarmup,
                SpeechRecognizer.class, recorder::speechRecognizerCreator,
                SpeechRecognizer.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, audio.vad(), globalWarmup,
                VoiceActivityDetector.class, recorder::voiceActivityDetectorCreator,
                VoiceActivityDetector.class, Detector.class, InferenceTask.class, AutoCloseable.class);

        if (audio.speechSynthesizer().enabled()) {
            boolean warmupTts = shouldWarmup(audio.speechSynthesizer(), globalWarmup);
            // Expose Phonemizer (not final EnglishPhonemizer) so ArC can create an @ApplicationScoped lazy proxy.
            SyntheticBeanBuildItem.ExtendedBeanConfigurator phonemizer = SyntheticBeanBuildItem.configure(Phonemizer.class)
                    .types(Phonemizer.class, AutoCloseable.class)
                    .scope(ApplicationScoped.class)
                    .defaultBean()
                    .setRuntimeInit()
                    .addInjectionPoint(MODEL_SOURCE_TYPE)
                    .createWith(recorder.phonemizerCreator())
                    .destroyer(BeanDestroyer.AutoCloseableDestroyer.class);
            if (warmupTts) {
                phonemizer.startup();
            }
            beans.produce(phonemizer.done());

            SyntheticBeanBuildItem.ExtendedBeanConfigurator tts = SyntheticBeanBuildItem.configure(SpeechSynthesizer.class)
                    .types(SpeechSynthesizer.class, InferenceTask.class, AutoCloseable.class)
                    .scope(ApplicationScoped.class)
                    .defaultBean()
                    .unremovable()
                    .setRuntimeInit()
                    .addInjectionPoint(MODEL_SOURCE_TYPE)
                    .addInjectionPoint(PHONEMIZER_TYPE)
                    .createWith(recorder.speechSynthesizerCreator())
                    .destroyer(BeanDestroyer.AutoCloseableDestroyer.class);
            if (warmupTts) {
                tts.startup();
            }
            beans.produce(tts.done());
        }
    }

    @BuildStep
    @Record(ExecutionTime.RUNTIME_INIT)
    void registerVisionBeans(
            Inference4jBuildTimeConfig buildConfig,
            Inference4jVisionRecorder visionRecorder,
            BuildProducer<SyntheticBeanBuildItem> beans) {
        VisionBuildConfig vision = buildConfig.vision();
        boolean globalWarmup = buildConfig.warmup();

        registerIfEnabled(beans, vision.imageClassifier(), globalWarmup,
                ImageClassifier.class, visionRecorder::imageClassifierCreator,
                ImageClassifier.class, Classifier.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, vision.objectDetector(), globalWarmup,
                ObjectDetector.class, visionRecorder::objectDetectorCreator,
                ObjectDetector.class, Detector.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, vision.poseDetector(), globalWarmup,
                PoseDetector.class, visionRecorder::poseDetectorCreator,
                PoseDetector.class, Detector.class, InferenceTask.class, AutoCloseable.class);

        registerIfEnabled(beans, vision.textDetector(), globalWarmup,
                TextDetector.class, visionRecorder::textDetectorCreator,
                TextDetector.class, Detector.class, InferenceTask.class, AutoCloseable.class);
    }

    private static <T> void registerIfEnabled(
            BuildProducer<SyntheticBeanBuildItem> beans,
            TaskToggle toggle,
            boolean globalWarmup,
            Class<T> beanClass,
            Supplier<Function<SyntheticCreationalContext<T>, T>> creatorSupplier,
            Class<?>... types) {
        if (!toggle.enabled()) {
            return;
        }
        SyntheticBeanBuildItem.ExtendedBeanConfigurator configurator = SyntheticBeanBuildItem.configure(beanClass)
                .types(types)
                .scope(ApplicationScoped.class)
                .defaultBean()
                .unremovable()
                .setRuntimeInit()
                .addInjectionPoint(MODEL_SOURCE_TYPE)
                .createWith(creatorSupplier.get())
                .destroyer(BeanDestroyer.AutoCloseableDestroyer.class);
        if (shouldWarmup(toggle, globalWarmup)) {
            configurator.startup();
        }
        beans.produce(configurator.done());
    }

    private static boolean shouldWarmup(TaskToggle toggle, boolean globalWarmup) {
        return toggle.warmup().orElse(globalWarmup);
    }
}
