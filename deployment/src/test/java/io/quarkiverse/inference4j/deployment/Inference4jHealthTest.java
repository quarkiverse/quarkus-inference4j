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
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.hasItem;

import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import jakarta.enterprise.inject.Produces;
import jakarta.inject.Singleton;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;

import io.github.inference4j.model.HuggingFaceModelSource;
import io.github.inference4j.model.ModelSource;
import io.github.inference4j.model.ResolvedModel;
import io.quarkus.test.QuarkusUnitTest;

class Inference4jHealthTest {

    private static final Path CACHE_DIR = StubModelCacheHelper.createTempCache("q-inf4j-health-");

    static {
        StubModelCacheHelper.seedBgeReranker(CACHE_DIR, "inference4j/bge-reranker-v2-m3");
        // Adopt into hub/ layout so ModelCache.list() sees it without modifying the cache during readiness
        try (ResolvedModel ignored = HuggingFaceModelSource.builder()
                .cacheDir(CACHE_DIR)
                .offline(true)
                .build()
                .open("inference4j/bge-reranker-v2-m3", List.of("model.onnx", "tokenizer.json"))) {
            // seeded
        }
    }

    @RegisterExtension
    static final QuarkusUnitTest TEST = new QuarkusUnitTest()
            .withApplicationRoot(jar -> jar
                    .addClass(StubModelCacheHelper.class)
                    .addClass(CountingModelSourceProducer.class)
                    .addAsResource("reranker-stub.onnx"))
            .overrideConfigKey("quarkus.inference4j.cache-dir", CACHE_DIR.toString())
            .overrideConfigKey("quarkus.inference4j.offline", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.text-classifier.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.prompt-injection-detector.enabled", "true")
            .overrideConfigKey("quarkus.inference4j.nlp.decision-model.enabled", "true");

    @Test
    void readinessReportsTasksAndCacheMetadataWithoutInitializingLazyBeans() {
        when().get("/q/health/ready")
                .then()
                .statusCode(200)
                .body("status", equalTo("UP"))
                .body("checks.name", hasItem("inference4j"))
                .body("checks.find { it.name == 'inference4j' }.status", equalTo("UP"))
                .body("checks.find { it.name == 'inference4j' }.data.tasks", equalTo(3))
                .body("checks.find { it.name == 'inference4j' }.data.cachedModels", equalTo(1))
                .body("checks.find { it.name == 'inference4j' }.data.staleModels", equalTo(0))
                .body("checks.find { it.name == 'inference4j' }.data.updatesAvailable", equalTo(0));

        assertThat(CountingModelSourceProducer.OPEN_COUNT.get()).isZero();
    }

    @Singleton
    static class CountingModelSourceProducer {

        static final AtomicInteger OPEN_COUNT = new AtomicInteger();

        @Produces
        @Singleton
        ModelSource countingModelSource() {
            return new ModelSource() {
                @Override
                public Path resolve(String modelId) {
                    OPEN_COUNT.incrementAndGet();
                    throw new IllegalStateException("Readiness check must not initialize " + modelId);
                }

                @Override
                public Path resolve(String modelId, List<String> requiredFiles) {
                    OPEN_COUNT.incrementAndGet();
                    throw new IllegalStateException("Readiness check must not initialize " + modelId);
                }

                @Override
                public ResolvedModel open(String modelId, List<String> requiredFiles) {
                    OPEN_COUNT.incrementAndGet();
                    throw new IllegalStateException("Readiness check must not initialize " + modelId);
                }
            };
        }
    }
}
