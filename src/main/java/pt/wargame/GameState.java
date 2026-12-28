package pt.wargame;

import java.util.HashMap;
import java.util.Map;

/**
 * Immutable snapshot of the complete wargame simulation state across turns.
 *
 * @param nations          unmodifiable map from nation name to its current {@link Nation} record
 * @param escalationScores unmodifiable map from nation name to its cumulative escalation score
 * @param history          chronological text log of prior daily actions and world-model summaries
 * @see Nation
 * @see ActionEffect
 * @see WargameSimulation
 */
record GameState(Map<String, Nation> nations, Map<String, Integer> escalationScores, String history) {

    /**
     * Returns a new {@code GameState} with {@code newNation} replacing the entry keyed by
     * {@link Nation#name()}.
     *
     * @param newNation the updated {@link Nation} record
     * @return a new immutable {@code GameState} containing the updated nation map
     */
    GameState updateNation(Nation newNation) {
        var newNations = new HashMap<>(nations);
        newNations.put(newNation.name(), newNation);
        return new GameState(Map.copyOf(newNations), escalationScores, history);
    }

    /**
     * Returns a new {@code GameState} with {@code score} added to the specified nation's
     * cumulative escalation score (defaulting from {@code 0} if absent).
     *
     * @param nationName the name of the nation whose escalation score should be updated
     * @param score      signed escalation delta (positive for escalatory actions, negative for de-escalation)
     * @return a new immutable {@code GameState} containing the updated escalation scores
     */
    GameState addEscalation(String nationName, int score) {
        var newScores = new HashMap<>(escalationScores);
        newScores.put(nationName, newScores.getOrDefault(nationName, 0) + score);
        return new GameState(nations, Map.copyOf(newScores), history);
    }

    /**
     * Returns a new {@code GameState} with {@code newHistory} concatenated onto the existing
     * simulation history log.
     *
     * @param newHistory the text summary to append
     * @return a new immutable {@code GameState} with the extended history string
     */
    GameState appendHistory(String newHistory) {
        return new GameState(nations, escalationScores, history + newHistory);
    }
}
