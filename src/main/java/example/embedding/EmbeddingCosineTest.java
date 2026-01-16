package example.embedding;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.OnnxEmbeddingModel;
import dev.langchain4j.model.embedding.onnx.PoolingMode;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.CosineSimilarity;
import lombok.extern.slf4j.Slf4j;

import java.nio.file.Paths;

@Slf4j
public class EmbeddingCosineTest {
    public static void main(String[] args) {
        EmbeddingModel embeddingModel = new OnnxEmbeddingModel(
                Paths.get(
                        "/Users/pszanto/Downloads/sentence-transformers-paraphrase-multilingual-MiniLM-L12-v2/model_qint8_arm64.onnx"),
                Paths.get(
                        "/Users/pszanto/Downloads/sentence-transformers-paraphrase-multilingual-MiniLM-L12-v2/tokenizer.json"),
                PoolingMode.MEAN);

        String[] texts = new String[]{
                "apple",
                "Apfel",
                "apfel",
                "Apfel.",
                "Der Apfel fiel vom Baum.",
                "Der Apfel fiel vom Baum"
        };

        try {
            Embedding[] embs = new Embedding[texts.length];
            for (int i = 0; i < texts.length; i++) {
                Response<Embedding> r = embeddingModel.embed(texts[i]);
                embs[i] = r.content();
            }

            log.info("Pairwise cosines:");
            for (int i = 0; i < texts.length; i++) {
                for (int j = 0; j < texts.length; j++) {
                    double c = CosineSimilarity.between(embs[i], embs[j]);
                    log.info("cosine({}, {}) = {:.6f}", quote(texts[i]), quote(texts[j]), c);
                }
            }

        } catch (Exception e) {
            log.error("Failed to compute embeddings: {}", e.getMessage());
        }
    }

    private static String quote(String s) {
        return '"' + s + '"';
    }
}
