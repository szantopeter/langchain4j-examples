package example.embedding;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.OnnxEmbeddingModel;
import dev.langchain4j.model.embedding.onnx.PoolingMode;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import lombok.extern.slf4j.Slf4j;

import java.nio.file.FileSystems;
import java.nio.file.PathMatcher;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;

@Slf4j
public class EmbeddingTranslationExample {

    private static final String METADATA_FILE_NAME = "file_name";
    private static final String METADATA_LANGUAGE = "language";

    public static void main(String[] args) {
        new EmbeddingTranslationExample().demo();
    }

    private final DocumentSplitter documentByLineSplitter = document -> {

        String[] lines = document.text().split("\\s*\\R\\s*");
        ArrayList<TextSegment> segments = new ArrayList<>(lines.length);
        for (String line : lines) {

            String fileName = document.metadata().getString(METADATA_FILE_NAME);
            final String language = fileName.replaceAll(".*-([a-z]{2})\\.txt$", "$1");

            document.metadata().put(METADATA_LANGUAGE, language);

            segments.add(TextSegment.from(line, document.metadata()));
        }
        return segments;
    };

    private void demo() {
        //load documents from the file system
        PathMatcher pathMatcher = FileSystems.getDefault().getPathMatcher("glob:*.txt");
        List<Document>
                documents =
                FileSystemDocumentLoader.loadDocuments(
                        "/Users/pszanto/dev/src/langchain4j-docker-example/langchain4j-docker-example/src/main/resources/embedding-translation",
                        pathMatcher);

        // A custom embedding model is needed to support multilingual embeddings.

        // Download model and tokenizer from:
        // https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/onnx/model_qint8_arm64.onnx
        // https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/tokenizer.json

        // Create embedding model pointing to local ONNX model and tokenizer
        EmbeddingModel
                embeddingModel =
                new OnnxEmbeddingModel(Paths.get(
                        "/Users/pszanto/Downloads/sentence-transformers-paraphrase-multilingual-MiniLM-L12-v2/model_qint8_arm64.onnx"),
                        Paths.get(
                                "/Users/pszanto/Downloads/sentence-transformers-paraphrase-multilingual-MiniLM-L12-v2/tokenizer.json"),
                        PoolingMode.MEAN);

        EmbeddingStore<TextSegment> embeddingStore = ingestDocumentsToEmbeddingStore(documents, embeddingModel);

        Document englishDocument = documents.stream()
                .filter(document -> {
                    try {
                        String fileName = document.metadata() != null ?
                                document.metadata().getString(METADATA_FILE_NAME) : null;
                        return fileName != null && fileName.endsWith("-en.txt");
                    } catch (Exception e) {
                        log.error(e.getMessage(), e);
                        return false;
                    }
                })
                .findFirst()
                .orElse(null);

        List<String> englishTexts =
                documentByLineSplitter.split(englishDocument).stream().map(TextSegment::text).toList();

        documents.forEach(document -> {
            String language = document.metadata().getString(METADATA_LANGUAGE);
            log.info("Searching translations in {} language \n", language);

            englishTexts.forEach(englishText -> {

                EmbeddingSearchResult<TextSegment>
                        searchResult =
                        embeddingStore.search(EmbeddingSearchRequest.builder()
                                .queryEmbedding(embeddingModel.embed(englishText).content())
                                .minScore(0.5)
                                .maxResults(10)
                                .filter(metadataKey(METADATA_LANGUAGE).isEqualTo(language))
//                                .filter(metadataObject -> {
//                                    try {
//                                        Metadata metadata = (Metadata) metadataObject;
//                                        return language.equals(metadata.getString(METADATA_LANGUAGE));
//                                    } catch (Exception e) {
//                                        log.error(e.getMessage(), e);
//                                        return false;
//                                    }
//                                })
                                .build());

                if (searchResult.matches().isEmpty()) {
                    log.warn("No match found for '{}' in {} language.", englishText, language);
                } else {
                    log.info("Match to '{}' in {} language ", englishText, language);

                    searchResult.matches().forEach(result -> log.info("Found match with score {}. Text: {}",
                            result.score(),
                            result.embedded().text()));
                }
            });
        });
    }

    private EmbeddingStore<TextSegment> ingestDocumentsToEmbeddingStore(List<Document> documents,
                                                                        EmbeddingModel embeddingModel) {
        InMemoryEmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();

        EmbeddingStoreIngestor ingestor = EmbeddingStoreIngestor.builder()
                .documentSplitter(documentByLineSplitter)
                .embeddingModel(embeddingModel)
                .embeddingStore(embeddingStore)
                .build();

        documents.forEach(document -> {

            ingestor.ingest(document);

            log.info("Ingested {} into embedding store", document.metadata()
                    .getString(METADATA_FILE_NAME));
        });

        return embeddingStore;
    }

}