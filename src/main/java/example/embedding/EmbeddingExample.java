package example.embedding;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallenv15q.BgeSmallEnV15QuantizedEmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.CosineSimilarity;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import lombok.extern.slf4j.Slf4j;

/**
 * Demonstrates how to compute embeddings, measure similarity between them,
 * and perform similarity search using an in-memory embedding store.
 */
@Slf4j
public class EmbeddingExample {
    static void main() {

        EmbeddingModel embeddingModel = new BgeSmallEnV15QuantizedEmbeddingModel();
        Response<Embedding> embedding1 = embeddingModel.embed("Dog");
        Response<Embedding> embedding2 = embeddingModel.embed("Cat");
        Response<Embedding> embedding3 = embeddingModel.embed("Car");
        Response<Embedding> embedding4 = embeddingModel.embed("Hund");
        Response<Embedding> embedding5 = embeddingModel.embed("Kutya");
        log.info(String.valueOf(embedding1));

        log.info(String.valueOf(CosineSimilarity.between(embedding1.content(), embedding2.content())));
        log.info(String.valueOf(CosineSimilarity.between(embedding1.content(), embedding3.content())));
        log.info(String.valueOf(CosineSimilarity.between(embedding1.content(), embedding4.content())));
        log.info(String.valueOf(CosineSimilarity.between(embedding1.content(), embedding5.content())));

        InMemoryEmbeddingStore<String> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.add(embedding1.content(), "Dog");
        embeddingStore.add(embedding2.content(), "Cat");
        embeddingStore.add(embedding3.content(), "Car");
        embeddingStore.add(embedding4.content(), "Hund");
        embeddingStore.add(embedding5.content(), "Kutya");

        EmbeddingSearchResult<String> searchResult = embeddingStore.search(EmbeddingSearchRequest.builder()
                .queryEmbedding(embedding1.content())
                .maxResults(3)
                .minScore(0.7)
                .build());

        log.info("Closest matches to 'Dog':");
        searchResult.matches().forEach(r -> log.info("Found: {} with score: {}", r.embedded(), r.score()));

    }

}
