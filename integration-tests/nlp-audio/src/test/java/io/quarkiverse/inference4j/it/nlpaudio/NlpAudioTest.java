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
package io.quarkiverse.inference4j.it.nlpaudio;

import static io.restassured.RestAssured.when;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.hamcrest.Matchers.is;

import org.junit.jupiter.api.Test;

import io.quarkus.test.junit.QuarkusTest;

@QuarkusTest
class NlpAudioTest {

    @Test
    void runsNlpAudioHealthAndDashboardEndpoints() {
        String score = when().get("/it/rerank")
                .then()
                .statusCode(200)
                .extract()
                .asString();
        float parsed = Float.parseFloat(score);
        // Stub logit for pair [<s>, a, b, </s>, </s>, c, d, </s>] = [0, 4, 5, 2, 2, 6, 7, 2] -> 0.142
        float expected = (float) (1.0 / (1.0 + Math.exp(-0.142)));
        if (Math.abs(parsed - expected) > 1e-4f) {
            throw new AssertionError("Unexpected reranker score: " + parsed + " (expected " + expected + ")");
        }

        when().get("/it/decide")
                .then()
                .statusCode(200)
                .body(equalTo("f"));

        when().get("/it/vad")
                .then()
                .statusCode(200)
                .body(equalTo("0"));

        when().get("/it/stt-wav")
                .then()
                .statusCode(200)
                .body(equalTo("abc"));

        when().get("/q/health/ready")
                .then()
                .statusCode(200)
                .body("status", equalTo("UP"))
                .body("checks.find { it.name == 'inference4j' }.data.tasks", equalTo(4));

        when().get("/q/inference4j/api/cache")
                .then()
                .statusCode(200)
                .body("models", is(greaterThanOrEqualTo(4)));
    }
}
