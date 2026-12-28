package pt.gametheory;

import java.util.Objects;

/**
 * Reciprocal {@link Strategy} for the Iterated Prisoner's Dilemma implementing the classic
 * <em>Tit for Tat</em> rule.
 *
 * <p>The player starts by cooperating on the first round (when {@code opponentLastChoice} is
 * {@code null}) and thereafter mirrors whatever action the opponent chose in the previous round.
 * This strategy is nice (never defects first), retaliatory (punishes defection immediately),
 * and forgiving (returns to cooperation as soon as the opponent cooperates).</p>
 *
 * @see AlwaysCooperate
 * @see AlwaysDefect
 */
public class TitForTat implements  Strategy {

    /**
     * Cooperates on the first round and mimics the opponent's previous choice on subsequent rounds.
     *
     * @param opponentLastChoice the opponent's choice in the previous round, or {@code null} on the first round
     * @return {@link Choice#COOPERATE} if {@code opponentLastChoice} is {@code null}; otherwise {@code opponentLastChoice}
     */
    @Override
    public Choice makeChoice(final Choice opponentLastChoice) {
        return Objects.requireNonNullElse(opponentLastChoice, Choice.COOPERATE);
    }
}
