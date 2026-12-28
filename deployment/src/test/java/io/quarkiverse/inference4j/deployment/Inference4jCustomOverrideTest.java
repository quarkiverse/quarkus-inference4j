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

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.inject.Produces;
import jakarta.inject.Inject;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import io.github.inference4j.model.ModelSource;
import io.github.inference4j.nlp.ChoiceAnswer;
import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.DecisionRequest;
import io.github.inference4j.nlp.Decisions;
import io.github.inference4j.nlp.TextClassification;
import io.github.inference4j.nlp.TextClassifier;
import io.quarkus.test.QuarkusUnitTest;

class Inference4jCustomOverrideTest {

    @RegisterExtension
    static final QuarkusUnitTest TEST = new QuarkusUnitTest()
            .withApplicationRoot(jar -> jar.addClass(CustomBeans.class))
            .overrideConfigKey("quarkus.inference4j.nlp.text-classifier.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.enabled", "true");

    @Inject
    TextClassifier textClassifier;

    @Inject
    DecisionModel decisionModel;

    @Inject
    ModelSource modelSource;

    @Test
    void userBeansOverrideDefaultSyntheticBeans() {
        assertThat(textClassifier.classify("great"))
                .containsExactly(new TextClassification("CUSTOM", 0, 1.0f));
        assertThat(decisionModel.decide(DecisionRequest.of("x", "q",
                ChoiceQuestion.of("?", "a", "b"))).choice("q").choice())
                .isEqualTo("CUSTOM");
        assertThat(modelSource.resolve("any/model")).isEqualTo(Path.of("/custom/models/any/model"));
    }

    @ApplicationScoped
    static class CustomBeans {

        @Produces
        TextClassifier customTextClassifier() {
            return new TextClassifier() {
                @Override
                public List<TextClassification> classify(String text) {
                    return List.of(new TextClassification("CUSTOM", 0, 1.0f));
                }

                @Override
                public List<TextClassification> classify(String text, int topK) {
                    return classify(text);
                }

                @Override
                public void close() {
                }
            };
        }

        @Produces
        DecisionModel customDecisionModel() {
            return new DecisionModel() {
                @Override
                public Decisions decide(DecisionRequest request) {
                    return new Decisions(Map.of("q", new ChoiceAnswer("CUSTOM", 1.0f, Map.of("CUSTOM", 1.0f))));
                }

                @Override
                public void close() {
                }
            };
        }

        @Produces
        ModelSource customModelSource() {
            return modelId -> Path.of("/custom/models").resolve(modelId);
        }
    }
}
