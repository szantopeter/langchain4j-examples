package example.structured_output;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.output.structured.Description;
import dev.langchain4j.service.AiServices;
import lombok.ToString;
import lombok.extern.slf4j.Slf4j;

import java.time.LocalDate;

import static dev.langchain4j.model.chat.Capability.RESPONSE_FORMAT_JSON_SCHEMA;
import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

/**
 * Demonstrates how to extract structured output using JSON Schema capability.
 */
@Slf4j
public class StructuredOutputWithJSONSchema {

    public static void main() {

        log.info("demoPersonExtractor");

        ChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .supportedCapabilities(RESPONSE_FORMAT_JSON_SCHEMA) // see [2] below
                .strictJsonSchema(true)
                .logRequests(true)
                .logResponses(true)
                .build();

        PersonExtractor personExtractor = AiServices.create(PersonExtractor.class, model);

        String text = """
                There is a man called John Doe who was born on July 4th, 1968.
                """;

        Person person = personExtractor.extractPersonFrom(text);

        log.info(String.valueOf(person)); // Person { firstName = "John", lastName = "Doe", birthDate = 1968-07-04, address = Address { ... } }

    }

    interface PersonExtractor {

        @dev.langchain4j.service.UserMessage("Extract information about a person from {{it}}")
        Person extractPersonFrom(String text);
    }

    @Description("an address") // you can add an optional description to help an LLM have a better understanding
    @ToString
    static class Address {
        String street;
        Integer streetNumber;
        String city;
    }

    @ToString
    static class Person {

        @Description("first name of a person")
        // you can add an optional description to help an LLM have a better understanding
        String
                firstName;
        String lastName;
        LocalDate birthDate;
        Address address;
    }
}
