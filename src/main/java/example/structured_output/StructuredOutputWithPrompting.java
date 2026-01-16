package example.structured_output;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.output.structured.Description;
import dev.langchain4j.service.AiServices;
import lombok.ToString;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.time.LocalDate;

import static dev.langchain4j.model.openai.OpenAiChatModelName.GPT_4_O_MINI;

/**
 * Demonstrates how to extract structured output using prompting.
 */
public class StructuredOutputWithPrompting {

    private static final Logger log = LoggerFactory.getLogger(StructuredOutputWithPrompting.class);

    public static void main() {

        log.info("demoPersonExtractor");

        ChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://langchain4j.dev/demo/openai/v1")
                .apiKey("demo")
                .modelName(GPT_4_O_MINI)
                .logRequests(true)
                .logResponses(true)
                .build();

        PersonExtractor personExtractor = AiServices.create(PersonExtractor.class, model);

        String text = """
                In 1968, amidst the fading echoes of Independence Day,
                a child named John arrived under the calm evening sky.
                This newborn, bearing the surname Doe, marked the start of a new journey.
                He was welcomed into the world at 345 Whispering Pines Avenue
                a quaint street nestled in the heart of Springfield
                an abode that echoed with the gentle hum of suburban dreams and aspirations.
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
