package pt.gametheory;

/**
 * Defines a decision-making policy for a {@link Player} in the Iterated Prisoner's Dilemma.
 *
 * <p>Implementations decide whether to {@link Choice#COOPERATE} or {@link Choice#DEFECT}
 * on each round based on the opponent's action in the immediately preceding round.</p>
 *
 * @see AlwaysCooperate
 * @see AlwaysDefect
 * @see TitForTat
 */
public interface Strategy {

    /**
     * Selects the player's action for the current round.
     *
     * @param opponentLastChoice the opponent's choice from the previous round, or {@code null} on the first round
     * @return the {@link Choice} to play in the current round
     */
    Choice makeChoice(final Choice opponentLastChoice);
}
