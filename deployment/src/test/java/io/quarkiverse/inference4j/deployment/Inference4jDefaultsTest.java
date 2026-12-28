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

import static io.restassured.RestAssured.when;
import static org.assertj.core.api.Assertions.assertThat;

import jakarta.inject.Inject;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.SpeechSynthesizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.dashboard.ModelCacheService;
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
import io.quarkus.arc.Arc;
import io.quarkus.test.QuarkusUnitTest;

class Inference4jDefaultsTest {

    @RegisterExtension
    static final QuarkusUnitTest TEST = new QuarkusUnitTest();

    @Inject
    ModelSource modelSource;

    @Inject
    HuggingFaceModelSource huggingFaceModelSource;

    @Inject
    ModelCache modelCache;

    @Inject
    ModelCacheService modelCacheService;

    @Test
    void modelCacheBeansAreAvailableByDefault() {
        assertThat(modelSource).isNotNull().isSameAs(huggingFaceModelSource);
        assertThat(modelCache).isNotNull();
        assertThat(modelCacheService).isNotNull();
    }

    @Test
    void noTaskBeansAreRegisteredByDefault() {
        assertThat(Arc.container().instance(TextClassifier.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(TextEmbedder.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(SearchReranker.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(NamedEntityRecognizer.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(PromptInjectionDetector.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(ZeroShotEntityRecognizer.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(DecisionModel.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(SpeechRecognizer.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(VoiceActivityDetector.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(SpeechSynthesizer.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(Phonemizer.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(ImageClassifier.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(ObjectDetector.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(PoseDetector.class).isAvailable()).isFalse();
        assertThat(Arc.container().instance(TextDetector.class).isAvailable()).isFalse();
    }

    @Test
    void dashboardIsDisabledByDefault() {
        when().get("/q/inference4j/")
                .then()
                .statusCode(404);
    }
}
