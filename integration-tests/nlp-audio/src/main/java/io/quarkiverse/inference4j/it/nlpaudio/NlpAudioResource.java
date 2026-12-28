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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.core.MediaType;

import io.github.inference4j.audio.SpeechRecognizer;
import io.github.inference4j.audio.VoiceActivityDetector;
import io.github.inference4j.nlp.ChoiceQuestion;
import io.github.inference4j.nlp.DecisionModel;
import io.github.inference4j.nlp.SearchReranker;

@Path("/it")
@Produces(MediaType.TEXT_PLAIN)
public class NlpAudioResource {

    @Inject
    SearchReranker reranker;

    @Inject
    DecisionModel decisionModel;

    @Inject
    VoiceActivityDetector vad;

    @Inject
    SpeechRecognizer speechRecognizer;

    @GET
    @Path("/rerank")
    public String rerank() {
        return Float.toString(reranker.score("a b", "c d"));
    }

    @GET
    @Path("/decide")
    public String decide() {
        return decisionModel.decide("a b", ChoiceQuestion.of("a", "b", "f")).choice();
    }

    @GET
    @Path("/vad")
    public String vad() {
        return Integer.toString(vad.detect(new float[16000], 16000).size());
    }

    @GET
    @Path("/stt-wav")
    public String sttWav() throws IOException {
        java.nio.file.Path wavFile = Files.createTempFile("inf4j-it-", ".wav");
        try {
            Files.write(wavFile, createSilentPcm16Wav(16000, 16000));
            return speechRecognizer.transcribe(wavFile).text();
        } finally {
            Files.deleteIfExists(wavFile);
        }
    }

    private static byte[] createSilentPcm16Wav(int sampleRate, int numSamples) {
        int channels = 1;
        int bitsPerSample = 16;
        int blockAlign = channels * (bitsPerSample / 8);
        int byteRate = sampleRate * blockAlign;
        int dataSize = numSamples * blockAlign;
        ByteBuffer buf = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN);
        buf.put("RIFF".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(36 + dataSize);
        buf.put("WAVE".getBytes(StandardCharsets.US_ASCII));
        buf.put("fmt ".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(16);
        buf.putShort((short) 1);
        buf.putShort((short) channels);
        buf.putInt(sampleRate);
        buf.putInt(byteRate);
        buf.putShort((short) blockAlign);
        buf.putShort((short) bitsPerSample);
        buf.put("data".getBytes(StandardCharsets.US_ASCII));
        buf.putInt(dataSize);
        return buf.array();
    }
}
