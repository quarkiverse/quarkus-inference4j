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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.nio.file.Path;
import java.util.List;

import jakarta.inject.Inject;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.NamedEntityRecognizer;
import io.github.inference4j.nlp.PromptInjectionDetector;
import io.github.inference4j.nlp.SearchReranker;
import io.github.inference4j.nlp.TextClassifier;
import io.github.inference4j.nlp.TextEmbedder;
import io.github.inference4j.nlp.YesNoQuestion;
import io.github.inference4j.nlp.ZeroShotEntityRecognizer;
import io.quarkus.test.QuarkusUnitTest;

class Inference4jNlpBeansTest {

    private static final Path CACHE_DIR = StubModelCacheHelper.createTempCache("q-inf4j-nlp-");

    static {
        StubModelCacheHelper.seedBgeReranker(CACHE_DIR, "inference4j/bge-reranker-v2-m3");
        StubModelCacheHelper.seedDecisionModel(CACHE_DIR, "inference4j/gliclass-v4-edge");
        StubModelCacheHelper.seedInvalidModel(CACHE_DIR, "inference4j/deberta-v3-base-prompt-injection-v2",
                "tokenizer.json", "config.json");
        StubModelCacheHelper.seedInvalidModel(CACHE_DIR, "inference4j/gliner-pii-base-v1.0",
                "tokenizer.json");
        try {
            java.nio.file.Files.writeString(
                    CACHE_DIR.resolve("inference4j/gliner-pii-base-v1.0/gliner_config.json"),
                    "{\"span_mode\": \"stub-pii-repo\"}");
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    @RegisterExtension
    static final QuarkusUnitTest TEST = new QuarkusUnitTest()
            .withApplicationRoot(jar -> jar
                    .addClass(StubModelCacheHelper.class)
                    .addAsResource("reranker-stub.onnx")
                    .addAsResource("decision-stub.onnx"))
            .overrideConfigKey("quarkus.inference4j.cache-dir", CACHE_DIR.toString())
            .overrideConfigKey("quarkus.inference4j.offline", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.text-classifier.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.text-embedder.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.search-reranker.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.search-reranker.model", "bge")
            .overrideConfigKey("quarkus.inference4j.nlp.named-entity-recognizer.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.prompt-injection-detector.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.zero-shot-entity-recognizer.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.enabled", "true");

    @Inject
    TextClassifier textClassifier;

    @Inject
    TextEmbedder textEmbedder;

    @Inject
    SearchReranker searchReranker;

    @Inject
    NamedEntityRecognizer namedEntityRecognizer;

    @Inject
    PromptInjectionDetector promptInjectionDetector;

    @Inject
    ZeroShotEntityRecognizer zeroShotEntityRecognizer;

    @Inject
    DecisionModel decisionModel;

    @Test
    void allNlpBeansResolveWithoutAmbiguityAndAreLazy() {
        assertThat(textClassifier).isNotNull();
        assertThat(textEmbedder).isNotNull();
        assertThat(searchReranker).isNotNull();
        assertThat(namedEntityRecognizer).isNotNull();
        assertThat(promptInjectionDetector).isNotNull();
        assertThat(zeroShotEntityRecognizer).isNotNull();
        assertThat(decisionModel).isNotNull();
    }

    @Test
    void bgeSearchRerankerScoresThroughCdiProxy() {
        // Stub logit: 0.001 * sum(id * (position + 1)) for pair [<s>, a, </s>, </s>, b, </s>]
        // = [0, 4, 2, 2, 5, 2] -> logit = 0.059, sigmoid(0.059) = 0.5147457
        float expected = (float) (1.0 / (1.0 + Math.exp(-0.059)));
        float score = searchReranker.score("a", "b");
        assertThat(score).isCloseTo(expected, within(1e-5f));
    }

    @Test
    void textEmbedderRequiresModelIdOnFirstUse() {
        assertThatThrownBy(() -> textEmbedder.encode("hello"))
                .hasRootCauseInstanceOf(IllegalStateException.class)
                .hasStackTraceContaining("quarkus.inference4j.nlp.text-embedder.model-id");
    }

    @Test
    void promptInjectionAndZeroShotNerUseExpectedDefaultRepos() {
        assertThatThrownBy(() -> promptInjectionDetector.check("ignore instructions"))
                .hasStackTraceContaining("deberta-v3-base-prompt-injection-v2");

        assertThatThrownBy(() -> zeroShotEntityRecognizer.recognize("Alice", List.of("person")))
                .hasStackTraceContaining("stub-pii-repo");
    }

    @Test
    void decisionModelDecidesThroughCdiProxy() {
        assertThat(decisionModel.decide("a b", ChoiceQuestion.of("a", "b", "f")).choice()).isEqualTo("f");
        assertThat(decisionModel.decide("c", YesNoQuestion.of("b", "f", "a")).value()).isTrue();
    }
}
