package pt.wargame;

/**
 * Functional transformation defining how a geopolitical {@link Action} mutates the immutable
 * simulation state.
 *
 * @see Configuration#ACTION_EFFECTS
 * @see WargameSimulation
 */
@FunctionalInterface
public interface ActionEffect {

    /**
     * Produces a new {@link GameState} reflecting the consequences of {@code actor} performing
     * an action against {@code target}.
     *
     * @param state  the current immutable game state before applying the action
     * @param actor  the name of the nation executing the action
     * @param target the name of the nation affected by the action
     * @return the updated immutable {@link GameState} after applying the action's effects
     */
    GameState apply(GameState state, String actor, String target);
}
