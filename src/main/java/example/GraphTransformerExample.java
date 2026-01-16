package example;

import dev.langchain4j.community.data.document.graph.GraphDocument;
import dev.langchain4j.community.data.document.graph.GraphEdge;
import dev.langchain4j.community.data.document.graph.GraphNode;
import dev.langchain4j.community.data.document.transformer.graph.GraphTransformer;
import dev.langchain4j.community.data.document.transformer.graph.LLMGraphTransformer;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import lombok.extern.slf4j.Slf4j;

import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

@Slf4j
public class GraphTransformerExample {

    static void main() {

        ChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .logRequests(true)
                .logResponses(true)
                .build();

        // Create a GraphTransformer backed by an LLM
        GraphTransformer transformer = new LLMGraphTransformer(model, null, null, null, null, "", null);


        // Input document
        Document
                document =
                Document.from("""
                        Marie Curie, born in Poland, moved to France where she met Pierre Curie at the University of Paris. Together, they discovered the elements polonium and radium, which led to Marie winning two Nobel Prizes in Physics and Chemistry. Their daughter, Irène Joliot-Curie, also became a Nobel laureate. The Curies' research contributed significantly to the development of modern physics and medicine.
                        """);
        // Transform the document
        GraphDocument graphDocument = transformer.transform(document);

        for (GraphNode node : graphDocument.nodes()) {
            log.info("Node: {}", node.id());
            for (GraphEdge edge : graphDocument.relationships()) {
                if (edge.sourceNode().id().equals(node.id())) {
                    log.info(" - [OUT] {} -> {}", edge.type(), edge.targetNode().id());
                }
                if (edge.targetNode().id().equals(node.id())) {
                    log.info(" - [IN]  {} <- {}", edge.type(), edge.sourceNode().id());
                }
            }
        }

    }
}
