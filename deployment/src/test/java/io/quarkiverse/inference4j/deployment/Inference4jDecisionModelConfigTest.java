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

import java.nio.file.Path;

import jakarta.inject.Inject;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import io.github.inference4j.exception.InputTooLongException;
import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.YesNoAnswer;
import io.github.inference4j.nlp.YesNoQuestion;
import io.quarkus.test.QuarkusUnitTest;

class Inference4jDecisionModelConfigTest {

    private static final Path CACHE_DIR = StubModelCacheHelper.createTempCache("q-inf4j-decision-cfg-");

    static {
        StubModelCacheHelper.seedDecisionModel(CACHE_DIR, "acme/custom-decision");
    }

    @RegisterExtension
    static final QuarkusUnitTest TEST = new QuarkusUnitTest()
            .withApplicationRoot(jar -> jar
                    .addClass(StubModelCacheHelper.class)
                    .addAsResource("decision-stub.onnx"))
            .overrideConfigKey("quarkus.inference4j.cache-dir", CACHE_DIR.toString())
            .overrideConfigKey("quarkus.inference4j.offline", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.model-id", "acme/custom-decision")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.yes-no-threshold", "0.95")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.max-length", "10");

    @Inject
    DecisionModel decisionModel;

    @Test
    void forwardsModelIdThresholdAndMaxLength() {
        // softmax(1.3, 0.8) ~= 0.622 < 0.95
        YesNoAnswer answer = decisionModel.decide("c", YesNoQuestion.of("b", "f", "a"));
        assertThat(answer.probability()).isGreaterThan(0.5f).isLessThan(0.95f);
        assertThat(answer.value()).isFalse();
        assertThatThrownBy(() -> decisionModel.decide("a", ChoiceQuestion.of("a b c d e", "b", "f")))
                .isInstanceOf(InputTooLongException.class);
    }
}
