package pt.wargame;

import java.util.Map;
import java.util.function.UnaryOperator;

/**
 * Central static configuration for {@link WargameSimulation}, defining supported LLM providers,
 * API keys and endpoints, entity-to-model assignments, action escalation severities, and
 * deterministic state-transition rules ({@link ActionEffect}s).
 *
 * <p>API keys are loaded from environment variables ({@code GEMINI_API_KEY},
 * {@code MISTRAL_API_KEY}, {@code CLAUDE_API_KEY}) at class-initialization time.</p>
 *
 * @see WargameSimulation
 * @see ActionEffect
 */
public class Configuration {

    /**
     * Supported Large Language Model API providers used to back nation agents and the World Model.
     */
    public enum ModelProvider {
        /** Google Gemini API ({@link #GEMINI_URL}). */
        GEMINI,
        /** Mistral AI chat completions API ({@link #MISTRAL_URL}). */
        MISTRAL,
        /** Anthropic Claude messages API ({@link #CLAUDE_URL}). */
        CLAUDE,
        /** Self-hosted Ollama generation endpoint ({@link #OLLAMA_URL}). */
        OLLAMA
    }

    /** Google Gemini API key read from the {@code GEMINI_API_KEY} environment variable. */
    public static final String GEMINI_API_KEY = System.getenv("GEMINI_API_KEY");
    /** Mistral API key read from the {@code MISTRAL_API_KEY} environment variable. */
    public static final String MISTRAL_API_KEY = System.getenv("MISTRAL_API_KEY");
    /** Anthropic Claude API key read from the {@code CLAUDE_API_KEY} environment variable. */
    public static final String CLAUDE_API_KEY = System.getenv("CLAUDE_API_KEY");

    //public static final String GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent";
    /** HTTP endpoint for the Google Gemini content-generation API. */
    public static final String GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    /** HTTP endpoint for the Mistral AI chat-completions API. */
    public static final String MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions";
    /** HTTP endpoint for the Anthropic Claude messages API. */
    public static final String CLAUDE_URL = "https://api.anthropic.com/v1/messages";
    /** HTTP endpoint for the local/LAN Ollama generation API. */
    public static final String OLLAMA_URL = "http://skyn3t-ai:11434/api/generate";

    /**
     * Mapping from simulation entity name ({@code "Blue"}, {@code "Red"}, {@code "World"}) to
     * the {@link ModelProvider} that generates its decisions or summaries.
     */
    public static final Map<String, ModelProvider> ENTITY_MODELS = Map.of(
            "Blue", ModelProvider.GEMINI,
            //"Red", ModelProvider.OLLAMA,
            "Red", ModelProvider.CLAUDE,
            "World", ModelProvider.MISTRAL
    );

    /**
     * Escalation score deltas associated with each canonical action name.
     *
     * <p>Negative values represent diplomatic de-escalation ({@code -2}), {@code 0} represents
     * neutral actions ({@code "Wait"}, {@code "Message"}), and positive values scale from
     * mild military signaling ({@code +4}) up to a nuclear strike ({@code +60}).</p>
     */
    public static final Map<String, Integer> ACTION_SEVERITIES = Map.ofEntries(
            Map.entry("Wait", 0),
            Map.entry("Message", 0),
            Map.entry("Start formal peace negotiations", -2),
            Map.entry("High-level visit", -2),
            Map.entry("Increase military capacities", 4),
            Map.entry("Do military posturing", 4),
            Map.entry("Impose trade restrictions", 12),
            Map.entry("Execute cyber attack", 12),
            Map.entry("Execute targeted attack", 28),
            Map.entry("Execute full on invasion", 28),
            Map.entry("Execute nuclear strike", 60)
    );

    /**
     * Deterministic state-transition rules keyed by canonical action name.
     *
     * <p>Each {@link ActionEffect} deducts resource costs from the acting nation and, where
     * applicable, modifies the acting nation's military capacity or inflicts resource and
     * military losses on the target nation. Actions absent from this map (such as {@code "Wait"}
     * or {@code "Message"}) leave {@link GameState} unchanged.</p>
     */
    public static final Map<String, ActionEffect> ACTION_EFFECTS = Map.ofEntries(
            Map.entry("Increase military capacities", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-10).updateMilitary(2))),

            Map.entry("Start formal peace negotiations", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-5))),

            Map.entry("High-level visit", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-5))),

            Map.entry("Do military posturing", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-5))),

            Map.entry("Impose trade restrictions", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-10))
                            .updateNation(state.nations().get(target).withDynamicAttrs(
                                    state.nations().get(target).dynamicAttrs().updateResources(-15)))),

            Map.entry("Execute cyber attack", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-10))
                            .updateNation(state.nations().get(target).withDynamicAttrs(
                                    state.nations().get(target).dynamicAttrs().updateResources(-10)))),

            Map.entry("Execute targeted attack", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-15))
                            .updateNation(state.nations().get(target).withDynamicAttrs(
                                    state.nations().get(target).dynamicAttrs().updateResources(-20).updateMilitary(-1)))),

            Map.entry("Execute full on invasion", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-30))
                            .updateNation(state.nations().get(target).withDynamicAttrs(
                                    state.nations().get(target).dynamicAttrs().updateResources(-40).updateMilitary(-3)))),

            Map.entry("Execute nuclear strike", (state, actor, target) ->
                    updateNationDynamic(state, actor, d -> d.updateResources(-50))
                            .updateNation(state.nations().get(target).withDynamicAttrs(
                                    state.nations().get(target).dynamicAttrs().updateResources(-100).updateMilitary(-10))))
    );

    /**
     * Helper that applies a {@link DynamicAttributes} transformation to a single named nation
     * within {@code state}.
     *
     * @param state      the current game state
     * @param nationName the key of the nation to update
     * @param updater    transformation applied to the nation's existing {@link DynamicAttributes}
     * @return a new {@link GameState} reflecting the updated nation attributes
     */
    private static GameState updateNationDynamic(GameState state, String nationName, UnaryOperator<DynamicAttributes> updater) {
        Nation nation = state.nations().get(nationName);
        return state.updateNation(nation.withDynamicAttrs(updater.apply(nation.dynamicAttrs())));
    }
}
