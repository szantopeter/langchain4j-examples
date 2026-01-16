package example;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.MemoryId;
import dev.langchain4j.service.UserMessage;
import lombok.extern.slf4j.Slf4j;

import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

/**
 * Demonstrates how to create an AI assistant with per-user chat memory
 * using a ChatMemoryProvider.
 */
@Slf4j
public class ChatMemoryProviderExample {

    public static final int MEMORY_ID_KLAUS = 1;
    public static final int MEMORY_ID_FRANCINE = 2;

    public static void main(String[] args) {

        ChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .build();


        interface Assistant  {
            String chat(@MemoryId int memoryId, @UserMessage String message);
        }

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemoryProvider(memoryId -> MessageWindowChatMemory.withMaxMessages(10))
                .build();

        assistant.chat(MEMORY_ID_KLAUS, "Hello, my name is Klaus");
        assistant.chat(MEMORY_ID_FRANCINE, "Hello, my name is Francine");

        log.info(assistant.chat(MEMORY_ID_FRANCINE, "what is my name?"));
        log.info(assistant.chat(MEMORY_ID_KLAUS, "what is my name?"));
    }
}
