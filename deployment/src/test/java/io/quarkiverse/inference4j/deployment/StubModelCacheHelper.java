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

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Comparator;
import java.util.stream.Stream;

final class StubModelCacheHelper {

    private static final String SPECIAL_TOKEN = """
            {"id": %d, "content": "%s", "single_word": false, "lstrip": false, "rstrip": false, \
            "normalized": false, "special": true}""";

    static final String BGE_TOKENIZER = """
            {
              "version": "1.0",
              "added_tokens": [%s, %s, %s, %s],
              "normalizer": null,
              "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": "</s>", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}},
                         {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                "special_tokens": {
                  "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
                  "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}
                }
              },
              "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
                ["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0],
                ["\u2581c", -1.0], ["\u2581d", -1.0], ["\u2581e", -1.0], ["\u2581f", -1.0]]}
            }
            """.formatted(
            SPECIAL_TOKEN.formatted(0, "<s>"),
            SPECIAL_TOKEN.formatted(1, "<pad>"),
            SPECIAL_TOKEN.formatted(2, "</s>"),
            SPECIAL_TOKEN.formatted(3, "<unk>"));

    static final String DECISION_TOKENIZER = """
            {
              "version": "1.0",
              "added_tokens": [%s, %s, %s, %s, %s, %s, %s, %s],
              "normalizer": {"type": "NFC"},
              "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true},
              "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                         {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}},
                         {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
                "special_tokens": {
                  "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                  "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
                }
              },
              "model": {"type": "Unigram", "unk_id": 3, "byte_fallback": false, "vocab": [
                ["[PAD]", 0.0], ["[CLS]", 0.0], ["[SEP]", 0.0], ["[UNK]", 0.0], ["[MASK]", 0.0],
                ["<unused_5>", -100.0], ["<unused_6>", -100.0], ["<unused_7>", -100.0],
                ["\u2581a", -1.0], ["\u2581b", -1.0], ["\u2581c", -1.0], ["\u2581d", -1.0],
                ["\u2581e", -1.0], ["\u2581f", -1.0]]}
            }
            """.formatted(
            SPECIAL_TOKEN.formatted(0, "[PAD]"),
            SPECIAL_TOKEN.formatted(1, "[CLS]"),
            SPECIAL_TOKEN.formatted(2, "[SEP]"),
            SPECIAL_TOKEN.formatted(3, "[UNK]"),
            SPECIAL_TOKEN.formatted(4, "[MASK]"),
            SPECIAL_TOKEN.formatted(5, "<<LABEL>>"),
            SPECIAL_TOKEN.formatted(6, "<<SEP>>"),
            SPECIAL_TOKEN.formatted(7, "<<EXAMPLE>>"));

    private static final String KITTEN_CONFIG = """
            {
              "model_type": "kitten-tts-2",
              "language": "en",
              "phonemizer": "misaki-en-us",
              "sample_rate": 1000,
              "vocab": {".": 4, "a": 1, "b": 2, "c": 3, " ": 16, "…": 10},
              "framing": {
                "prefix_ids": [5],
                "suffix_ids": [10, 5],
                "unknown_symbols": "drop",
                "max_phonemes_per_chunk": 8,
                "sentence_split_regex": "(?<=[.!?…])\\\\s+"
              },
              "style": {"rows": 8, "dim": 256},
              "speed": {"default": 1.0},
              "postprocessing": {
                "samples_per_frame": 4,
                "clip_min": -1.0,
                "clip_max": 1.0,
                "trim_start_token_after_first_chunk": true,
                "trim_end_token": true,
                "fade_max_samples": 2,
                "fade_length_divisor": 8,
                "chunk_gap_seconds": 0.005
              },
              "default_voice": "alpha",
              "voices": [
                {"id": "alpha", "name": "Alpha", "description": "First voice", "file": "voices/alpha.bin"},
                {"id": "beta", "name": "Beta", "description": "Second voice", "file": "voices/beta.bin"}
              ]
            }
            """;

    private static final String KOKORO_CONFIG = """
            {
              "model_type": "kokoro",
              "version": "1.0",
              "sample_rate": 1000,
              "phoneme_alphabet": "misaki",
              "pad_token_id": 0,
              "start_token_id": 5,
              "end_token_id": 6,
              "max_phonemes": 8,
              "style_dim": 256,
              "style_rows": 4,
              "style_index": "len(phonemes) - 1",
              "default_speed": 1.0,
              "default_voice": "af_alpha",
              "vocab": {"$": 0, ".": 4, "a": 1, "b": 2, "c": 3, " ": 16},
              "voices": {
                "af_alpha": {"file": "voices/af_alpha.bin", "language": "en-us", "gender": "female", "grade": "A"},
                "bm_beta": {"file": "voices/bm_beta.bin", "language": "en-gb", "gender": "male", "grade": "C"}
              }
            }
            """;

    private StubModelCacheHelper() {
    }

    static Path createTempCache(String prefix) {
        try {
            return Files.createDirectories(Path.of("target", "test-model-cache", prefix).toAbsolutePath());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedBgeReranker(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/reranker-stub.onnx", dir.resolve("model.onnx"));
            Files.writeString(dir.resolve("tokenizer.json"), BGE_TOKENIZER, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedDecisionModel(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/decision-stub.onnx", dir.resolve("model.onnx"));
            Files.writeString(dir.resolve("tokenizer.json"), DECISION_TOKENIZER, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedInvalidModel(Path cacheDir, String modelId, String... extraFiles) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            Files.writeString(dir.resolve("model.onnx"), "not an onnx model", StandardCharsets.UTF_8);
            for (String extra : extraFiles) {
                Files.writeString(dir.resolve(extra), "{}", StandardCharsets.UTF_8);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedKittenTts(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            Files.createDirectories(dir.resolve("voices"));
            copyStub("/kitten-stub.onnx", dir.resolve("model.onnx"));
            writePack(dir.resolve("voices/alpha.bin"), 8, 0f);
            writePack(dir.resolve("voices/beta.bin"), 8, 0.5f);
            Files.writeString(dir.resolve("config.json"), KITTEN_CONFIG, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedKokoroTts(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            Files.createDirectories(dir.resolve("voices"));
            copyStub("/kokoro-stub.onnx", dir.resolve("model.onnx"));
            writePack(dir.resolve("voices/af_alpha.bin"), 4, 0f);
            writePack(dir.resolve("voices/bm_beta.bin"), 4, 0.5f);
            Files.writeString(dir.resolve("config.json"), KOKORO_CONFIG, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedSileroVad(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/silero-vad.onnx", dir.resolve("model.onnx"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedWav2Vec2(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/wav2vec2-abc.onnx", dir.resolve("model.onnx"));
            Files.writeString(dir.resolve("vocab.json"),
                    "{\"<pad>\": 0, \"a\": 1, \"b\": 2, \"c\": 3, \"|\": 4}",
                    StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedDetectorStub(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/detector-stub.onnx", dir.resolve("model.onnx"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static void seedPoseStub(Path cacheDir, String modelId) {
        try {
            Path dir = prepareRepoDir(cacheDir, modelId);
            copyStub("/pose-stub.onnx", dir.resolve("model.onnx"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Path prepareRepoDir(Path cacheDir, String modelId) throws IOException {
        deleteRecursively(cacheDir.resolve("hub/models--" + modelId.replace("/", "--")));
        deleteRecursively(cacheDir.resolve(modelId));
        return Files.createDirectories(cacheDir.resolve(modelId));
    }

    private static void deleteRecursively(Path dir) throws IOException {
        if (!Files.exists(dir)) {
            return;
        }
        try (Stream<Path> paths = Files.walk(dir)) {
            for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(path);
            }
        }
    }

    private static void copyStub(String resource, Path target) throws IOException {
        try (InputStream stub = StubModelCacheHelper.class.getResourceAsStream(resource)) {
            if (stub == null) {
                throw new IllegalStateException("Missing test resource: " + resource);
            }
            Files.copy(stub, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void writePack(Path file, int rows, float base) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(rows * 256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < 256; column++) {
                buffer.putFloat(column == 0 ? base + 0.01f * row : 0f);
            }
        }
        Files.write(file, buffer.array());
    }
}
