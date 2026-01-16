package example;

import dev.langchain4j.agent.tool.Tool;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.service.AiServices;
import lombok.extern.slf4j.Slf4j;

import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

/**
 * Demonstrates how to create an AI assistant with tool usage capabilities.
 */
@Slf4j
public class ToolExample {

    static class Tools {

        @Tool
        int add(int a, int b) {
            log.info("Executing add tool with arguments: {}, {}", a, b);
            return a + b;
        }

        @Tool
        int multiply(int a, int b) {
            log.info("Executing multiply tool with arguments: {}, {}", a, b);
            return a * b;
        }
    }

    interface Assistant  {

        String chat(String message);
    }

    public static void main() {
        OpenAiChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .logRequests(true)
                .logResponses(true)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .tools(new Tools())
                .build();

        String answer = assistant.chat("What is 1+2 and 3*4?");
        log.info(answer);
    }

}
