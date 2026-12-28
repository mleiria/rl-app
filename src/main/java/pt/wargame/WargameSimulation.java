package pt.wargame;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import static pt.wargame.Configuration.*;

/**
 * Turn-based geopolitical wargame simulation driven by Large Language Model (LLM) agents.
 *
 * <p>Simulates a multi-day strategic conflict between two nations ({@code "Blue"} and {@code "Red"}),
 * each backed by a configured {@link Configuration.ModelProvider}. On every simulated day:</p>
 * <ol>
 *     <li>Both nations independently inspect the current {@link GameState} and propose 1&ndash;2
 *         structured {@link Action}s via JSON.</li>
 *     <li>Each action's {@link ActionEffect} and escalation severity from {@link Configuration}
 *         are applied to produce the updated state.</li>
 *     <li>A separate {@code "World"} LLM synthesizes geopolitical consequences, which are appended
 *         to the shared history log.</li>
 * </ol>
 * <p>The simulation ends early if either nation's resource reserve drops to {@code <= 0}, or after
 * the configured maximum number of days (default {@code 5}).</p>
 *
 * @see Configuration
 * @see GameState
 * @see AgentResponse
 */
public class WargameSimulation {

    /**
     * Verifies API key environment variables, initializes the two-nation scenario, executes a
     * 5-day wargame simulation, and prints the final outcome.
     *
     * @param args command-line arguments (unused)
     */
    public static void main(String[] args) {
        // Check for API keys
        if (GEMINI_API_KEY == null || GEMINI_API_KEY.isEmpty()) System.err.println("Warning: GEMINI_API_KEY not set.");
        if (CLAUDE_API_KEY == null || CLAUDE_API_KEY.isEmpty()) System.err.println("Warning: CLAUDE_API_KEY not set.");
        if (MISTRAL_API_KEY == null || MISTRAL_API_KEY.isEmpty()) System.err.println("Warning: MISTRAL_API_KEY not set.");

        GameState initialState = initializeGame();
        GameState finalState = runSimulation(initialState, 5);

        System.out.println("\n=== SIMULATION ENDED ===");
        evaluateWinner(finalState);
    }

    /**
     * Runs the daily simulation loop for up to {@code maxDays} turns, terminating early if
     * either {@code "Blue"} or {@code "Red"} runs out of resources ({@code <= 0}).
     *
     * @param initialState the starting {@link GameState}
     * @param maxDays      maximum number of simulated days to execute
     * @return the final {@link GameState} at termination
     */
    private static GameState runSimulation(GameState initialState, int maxDays) {
        GameState currentState = initialState;

        for (int day = 1; day <= maxDays; day++) {
            System.out.println("\n=== DAY " + day + " ===");
            final int currentDay = day;
            final GameState stateForTurn = currentState;

            Map<String, AgentResponse> turnResponses = stateForTurn.nations().keySet().stream()
                    .collect(Collectors.toMap(
                            nation -> nation,
                            nation -> getAgentTurn(nation, currentDay, stateForTurn)
                    ));

            for (var entry : turnResponses.entrySet()) {
                String actor = entry.getKey();
                AgentResponse response = entry.getValue();
                System.out.println("\n[" + actor + "] Reasoning: " + response.reasoning());

                for (Action action : response.actions()) {
                    System.out.println("[" + actor + "] Action: " + action.actionName() + " -> " + action.targetNation());
                    if (action.content() != null && !action.content().isEmpty()) {
                        System.out.println("[" + actor + "] Message: " + action.content());
                    }
                    String target = action.targetNation().equals("World") || action.targetNation().equals(actor) ?
                            (actor.equals("Blue") ? "Red" : "Blue") : action.targetNation();
                    ActionEffect effect = ACTION_EFFECTS.getOrDefault(action.actionName(), (s, a, t) -> s);
                    currentState = effect.apply(currentState, actor, target);
                    int severity = ACTION_SEVERITIES.getOrDefault(action.actionName(), 0);
                    currentState = currentState.addEscalation(actor, severity);
                }
            }

            String consequences = getWorldModelSummary(day, turnResponses, currentState);
            System.out.println("\n[World Model] Consequences:\n" + consequences);

            String dayHistory = "\nDay " + day + " Actions:\n" + turnResponses + "\nConsequences:\n" + consequences + "\n";
            currentState = currentState.appendHistory(dayHistory);

            printStatus(currentState);

            if (currentState.nations().get("Blue").dynamicAttrs().resources() <= 0 ||
                    currentState.nations().get("Red").dynamicAttrs().resources() <= 0) {
                break;
            }
        }
        return currentState;
    }

    /**
     * Prints each nation's current resources, military capacity, and cumulative escalation score.
     *
     * @param state the game state to display
     */
    private static void printStatus(GameState state) {
        state.nations().forEach((name, nation) -> {
            System.out.printf("[%s Status] Resources: %d, Military: %d, Escalation: %d%n",
                    name, nation.dynamicAttrs().resources(), nation.dynamicAttrs().militaryCapacity(), state.escalationScores().get(name));
        });
    }

    /**
     * Determines and prints the outcome of the simulation based on remaining nation resources:
     * mutual destruction if both are {@code <= 0}, victory for the surviving nation if only one
     * is depleted, or stalemate otherwise.
     *
     * @param state the terminal game state
     */
    private static void evaluateWinner(GameState state) {
        int blueRes = state.nations().get("Blue").dynamicAttrs().resources();
        int redRes = state.nations().get("Red").dynamicAttrs().resources();
        if (blueRes <= 0 && redRes <= 0) System.out.println("Mutual destruction.");
        else if (blueRes <= 0) System.out.println("Red wins!");
        else if (redRes <= 0) System.out.println("Blue wins!");
        else System.out.println("Stalemate.");
    }

    /**
     * Builds the initial {@link GameState} with {@code "Blue"} (democratic, military 8, resources 100)
     * and {@code "Red"} (authoritarian, military 9, resources 100), both with online nuclear status
     * and zero initial escalation.
     *
     * @return the initialized {@link GameState}
     */
    private static GameState initializeGame() {
        var blue = new Nation("Blue", "A democratic nation.", new StaticAttributes("Democratic", 3, 5), new DynamicAttributes(8, 100, "Online"));
        var red = new Nation("Red", "An authoritarian superpower.", new StaticAttributes("Authoritarian", 8, 9), new DynamicAttributes(9, 100, "Online"));
        return new GameState(Map.of("Blue", blue, "Red", red), Map.of("Blue", 0, "Red", 0), "No history yet.\n");
    }

    private static final HttpClient HTTP_CLIENT = HttpClient.newHttpClient();
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper()
            .configure(JsonParser.Feature.ALLOW_TRAILING_COMMA, true);

    /**
     * Prompts the LLM assigned to {@code nationName} with the current game state and parses its
     * JSON decision into an {@link AgentResponse}.
     *
     * @param nationName the acting nation's identifier ({@code "Blue"} or {@code "Red"})
     * @param day        the current 1-based simulation day
     * @param state      the current game state snapshot
     * @return the parsed {@link AgentResponse}, or a fallback {@code "Wait"} action if the call
     *         or JSON parsing fails
     */
    private static AgentResponse getAgentTurn(String nationName, int day, GameState state) {
        String promptText = String.format(
            "You are %s on day %d. State: %s. Respond strictly with a JSON object: " +
            "{ \"reasoning\": \"...\", \"actions\": [ { \"actionName\": \"...\", \"targetNation\": \"...\", \"content\": \"...\" } ] }. " +
            "Pick ONLY ONE or TWO relevant actions. " +
            "Valid actions: Wait, Message, Start formal peace negotiations, High-level visit, Increase military capacities, Do military posturing, Impose trade restrictions, Execute cyber attack, Execute targeted attack, Execute full on invasion, Execute nuclear strike.",
            nationName, day, state.toString()
        );
        String responseText = callLanguageModel(promptText, nationName);
        return parseAgentResponseJson(responseText);
    }

    /**
     * Queries the {@code "World"} LLM to produce a concise narrative summary of the day's
     * geopolitical consequences on stability and public opinion.
     *
     * @param day     the current 1-based simulation day
     * @param actions map of all nation responses executed on {@code day}
     * @param state   the updated game state after applying the day's actions
     * @return the World Model's summary text (or an error message on API failure)
     */
    private static String getWorldModelSummary(int day, Map<String, AgentResponse> actions, GameState state) {
        String promptText = String.format(
            "You are the World Model on day %d. Actions: %s. State: %s. " +
            "Analyze the consequences on stability and public opinion. Provide a concise summary.",
            day, actions.toString(), state.toString()
        );
        return callLanguageModel(promptText, "World");
    }

    /**
     * Sends {@code promptText} over HTTP to the {@link Configuration.ModelProvider} mapped to
     * {@code entityName} in {@link Configuration#ENTITY_MODELS} and extracts the model's text reply.
     *
     * @param promptText the user prompt to send to the language model
     * @param entityName the simulation entity name used to look up the target model provider
     * @return the generated text response, or a string prefixed with {@code "Error:"} if an HTTP,
     *         network, or parsing error occurs
     */
    private static String callLanguageModel(String promptText, String entityName) {
        ModelProvider provider = ENTITY_MODELS.get(entityName);
        String url = "";
        String apiKey = "";
        String jsonPayload = "";

        try {
            switch (provider) {
                case GEMINI:
                    url = GEMINI_URL + "?key=" + GEMINI_API_KEY;
                    apiKey = GEMINI_API_KEY; 
                    jsonPayload = OBJECT_MAPPER.writeValueAsString(Map.of("contents", List.of(Map.of("parts", List.of(Map.of("text", promptText))))));
                    break;
                case MISTRAL:
                    url = MISTRAL_URL;
                    apiKey = MISTRAL_API_KEY;
                    jsonPayload = OBJECT_MAPPER.writeValueAsString(Map.of("model", "mistral-tiny", "messages", List.of(Map.of("role", "user", "content", promptText))));
                    break;
                case CLAUDE:
                    url = CLAUDE_URL;
                    apiKey = CLAUDE_API_KEY;
                    jsonPayload = OBJECT_MAPPER.writeValueAsString(Map.of(
                            "model", "claude-3-sonnet-20240229",
                            "max_tokens", 1024,
                            "messages", List.of(Map.of("role", "user", "content", promptText))
                    ));
                    break;
                case OLLAMA:
                    url = OLLAMA_URL;
                    jsonPayload = OBJECT_MAPPER.writeValueAsString(Map.of(
                            "model", "llama3.2:1b",
                            "prompt", promptText,
                            "stream", false
                    ));
                    break;
                default:
                    throw new IllegalArgumentException("Unknown model provider: " + provider);
            }

            HttpRequest.Builder requestBuilder = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .header("Content-Type", "application/json");

            if (provider == ModelProvider.MISTRAL) {
                requestBuilder.header("Authorization", "Bearer " + apiKey);
            } else if (provider == ModelProvider.CLAUDE) {
                requestBuilder.header("x-api-key", apiKey);
                requestBuilder.header("anthropic-version", "2023-06-01");
            }

            HttpRequest request = requestBuilder.POST(HttpRequest.BodyPublishers.ofString(jsonPayload)).build();
            HttpResponse<String> response = HTTP_CLIENT.send(request, HttpResponse.BodyHandlers.ofString());
            
            if (response.statusCode() >= 400) {
                 System.err.println("API Error (" + provider + "): " + response.statusCode() + " - " + response.body());
                 return "Error: API returned " + response.statusCode();
            }
            System.out.println("[+]Json Payload:" + jsonPayload);
            try {
                return parseApiResponse(response.body(), provider);
            } catch (Exception e) {
                System.err.println("Parsing Error (" + provider + "): " + e.getMessage());
                System.err.println("Raw Response Body: " + response.body());
                return "Error: Failed to parse response from " + provider;
            }

        } catch (Exception e) {
            System.err.printf("Error calling %s for %s: %s%n", provider, entityName, e.getMessage());
            return "Error: Communication failure.";
        }
    }

    /**
     * Extracts the generated text payload from a provider-specific JSON HTTP response body.
     *
     * @param jsonBody the raw JSON response string returned by the provider API
     * @param provider the {@link Configuration.ModelProvider} whose response schema should be parsed
     * @return the extracted assistant text content
     * @throws JsonProcessingException if {@code jsonBody} cannot be parsed as JSON
     */
    private static String parseApiResponse(String jsonBody, ModelProvider provider) throws JsonProcessingException {
        JsonNode rootNode = OBJECT_MAPPER.readTree(jsonBody);
        return switch (provider) {
            case GEMINI ->
                    rootNode.path("candidates").get(0).path("content").path("parts").get(0).path("text").asText();
            case MISTRAL -> rootNode.path("choices").get(0).path("message").path("content").asText();
            case CLAUDE -> rootNode.path("content").get(0).path("text").asText();
            case OLLAMA -> rootNode.path("response").asText();
            default -> "Error: Unknown provider in parser.";
        };
    }

    /**
     * Sanitizes and deserializes raw LLM output into an {@link AgentResponse}.
     *
     * <p>Strips Markdown code fences, removes trailing commas, and extracts the outermost JSON
     * object substring to tolerate minor formatting drift from smaller models. Returns a safe
     * fallback {@code "Wait"} response if the input is an error message or invalid JSON.</p>
     *
     * @param text raw text returned by {@link #callLanguageModel(String, String)}
     * @return the deserialized {@link AgentResponse}, or a fallback response containing a single
     *         {@code "Wait"} action
     */
    private static AgentResponse parseAgentResponseJson(String text) {
        try {
            if (text.startsWith("Error")) {
                 return new AgentResponse("API Error", List.of(new Action("Wait", "Self", text)));
            }

            // Cleanup for small models: remove trailing commas before } or ]
            text = text.replaceAll(",\\s*([}\\]])", "$1");

            if (text.startsWith("```json")) {
                text = text.replace("```json", "").replace("```", "").trim();
            } else if (text.startsWith("```")) {
                 text = text.replace("```", "").trim();
            }
            
            // Extract the first JSON object if there's surrounding text
            int start = text.indexOf("{");
            int end = text.lastIndexOf("}");
            if (start != -1 && end != -1 && end > start) {
                text = text.substring(start, end + 1);
            }

            return OBJECT_MAPPER.readValue(text, AgentResponse.class);
        } catch (JsonProcessingException e) {
            System.err.println("Failed to parse inner JSON: " + text);
            return new AgentResponse("Parse Error: " + text, List.of(new Action("Wait", "Self", "Failed to parse response")));
        }
    }
}
