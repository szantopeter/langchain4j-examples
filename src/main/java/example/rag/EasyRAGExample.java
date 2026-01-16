package example.rag;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.rag.content.ContentMetadata;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.Result;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import lombok.extern.slf4j.Slf4j;

import java.nio.file.FileSystems;
import java.nio.file.PathMatcher;
import java.util.List;

import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

/**
 * Demonstrates how to create a simple Retrieval-Augmented Generation (RAG) assistant
 * using Langchain4j's embedding store and content retriever.
 */
@Slf4j
public class EasyRAGExample {

    private Assistant assistant;

    public static void main() {

        new EasyRAGExample().demo();
    }

    private void demo() {
        //load documents from the file system
        PathMatcher pathMatcher = FileSystems.getDefault().getPathMatcher("glob:*.txt");
        List<Document>
                documents =
                FileSystemDocumentLoader.loadDocuments(
                        "src/main/resources/RAG-demo/",
                        pathMatcher);

        documents.forEach(document -> log.info("Loaded document: {}", document.metadata().getString("file_name")));


        //ingest documents into an in-memory embedding store
        InMemoryEmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        EmbeddingStoreIngestor.ingest(documents, embeddingStore);

        OpenAiChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .logRequests(true)
                .logResponses(true)
                .build();

        assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .contentRetriever(EmbeddingStoreContentRetriever.from(embeddingStore))
                .build();


        logChatResult("Create a bullet pointed list of what kind Personal Fees are there for the Standard plan?");
        logChatResult("How much do I pay for a credit card?");
        logChatResult("Give me the results in Hungarian");

    }

    private void logChatResult(String message) {
        Result<String> result = assistant.chat(message);

        log.info("--- Message to AI: {}", message);
        log.info("--- Response received ---");
        log.info("--- content: {}", result.content());
        log.info("--- tokenUsage: {}", result.tokenUsage());

        result.sources().forEach(content -> {

            Object score = content.metadata().get(ContentMetadata.SCORE);
            Object embeddingId = content.metadata().get(ContentMetadata.EMBEDDING_ID);

            log.info("--- Source used with Embedding ID: {} and score {}", embeddingId, score);

        });

        log.info("--- finishReason: {}", result.finishReason());
        log.info("--- toolExecutions: {}", result.toolExecutions());
        log.info("--- intermediateResponses: {}", result.intermediateResponses());
    }

    interface Assistant {

        Result<String> chat(String userMessage);
    }
}
