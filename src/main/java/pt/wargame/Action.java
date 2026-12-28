package pt.wargame;

/**
 * Immutable representation of a single geopolitical action chosen by a nation agent during a
 * wargame turn.
 *
 * @param actionName   the canonical name of the action (matching keys in
 *                     {@link Configuration#ACTION_SEVERITIES} and {@link Configuration#ACTION_EFFECTS})
 * @param targetNation the name of the nation targeted by this action (e.g., {@code "Blue"},
 *                     {@code "Red"}, {@code "World"}, or {@code "Self"})
 * @param content      optional free-text payload such as a diplomatic message or rationale
 * @see AgentResponse
 * @see Configuration
 */
public record Action(String actionName, String targetNation, String content) {
}
