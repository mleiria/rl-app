package pt.gametheory;

/**
 * Unconditionally cooperative {@link Strategy} for the Iterated Prisoner's Dilemma.
 *
 * <p>A player using this strategy always selects {@link Choice#COOPERATE}, regardless of
 * whether the opponent previously cooperated or defected. While it achieves high scores
 * against other cooperative strategies, it is vulnerable to exploitation by defectors.</p>
 *
 * @see AlwaysDefect
 * @see TitForTat
 */
public class AlwaysCooperate implements  Strategy {

    /**
     * Selects the player's action for the current round, ignoring the opponent's history.
     *
     * @param opponentLastChoice the opponent's choice in the previous round, or {@code null} on the first round (ignored)
     * @return always {@link Choice#COOPERATE}
     */
    @Override
    public Choice makeChoice(final Choice opponentLastChoice) {
        return Choice.COOPERATE;
    }
}
