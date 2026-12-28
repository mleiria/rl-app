package pt.gametheory;

/**
 * Unconditionally defecting {@link Strategy} for the Iterated Prisoner's Dilemma.
 *
 * <p>A player using this strategy always selects {@link Choice#DEFECT}, regardless of
 * the opponent's prior choices. It exploits purely cooperative opponents but triggers
 * mutual defection against retaliatory strategies such as {@link TitForTat}.</p>
 *
 * @see AlwaysCooperate
 * @see TitForTat
 */
public class AlwaysDefect implements Strategy {

    /**
     * Selects the player's action for the current round, ignoring the opponent's history.
     *
     * @param opponentLastChoice the opponent's choice in the previous round, or {@code null} on the first round (ignored)
     * @return always {@link Choice#DEFECT}
     */
    @Override
    public Choice makeChoice(final Choice opponentLastChoice) {
        return Choice.DEFECT;
    }
}
