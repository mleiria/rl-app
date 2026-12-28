package pt.rl.mdp.env;

import pt.rl.mdp.env.marl.MultiAgentEnvironment;
import pt.rl.mdp.vo.MultiAgentStepResult;

/**
 * Two-agent Iterated Prisoner's Dilemma {@link MultiAgentEnvironment} formulated as a
 * finite-horizon multi-agent reinforcement learning task.
 *
 * <p>Each agent chooses between {@link #COOPERATE} ({@code 0}) and {@link #DEFECT} ({@code 1}).
 * After each round, each agent's next state encodes only its opponent's immediately preceding action
 * ({@link #STATE_OPPONENT_COOPERATED} or {@link #STATE_OPPONENT_DEFECTED}), starting from
 * {@link #STATE_START} before round 1.</p>
 *
 * <p><b>Payoff Matrix {@code R(myAction, opponentAction)} (framed as negative prison years):</b></p>
 * <ul>
 *     <li>{@code R(COOPERATE, COOPERATE) = -1.0} (mutual cooperation)</li>
 *     <li>{@code R(COOPERATE, DEFECT) = -10.0} (sucker's payoff)</li>
 *     <li>{@code R(DEFECT, COOPERATE) = 0.0} (temptation payoff)</li>
 *     <li>{@code R(DEFECT, DEFECT) = -5.0} (mutual defection punishment)</li>
 * </ul>
 *
 * @see MultiAgentEnvironment
 * @see MultiAgentStepResult
 */
public class PrisionersDilemmaEnvironment implements MultiAgentEnvironment {

    /** Action code representing cooperation ({@code 0}). */
    public static final int COOPERATE = 0;
    /** Action code representing defection ({@code 1}). */
    public static final int DEFECT = 1;

    /** Initial state before any round has been played ({@code 0}). */
    public static final int STATE_START = 0;
    /** State indicating the opponent cooperated in the previous round ({@code 1}). */
    public static final int STATE_OPPONENT_COOPERATED = 1;
    /** State indicating the opponent defected in the previous round ({@code 2}). */
    public static final int STATE_OPPONENT_DEFECTED = 2;

    private final int roundsPerEpisode;
    private int currentRound;

    // Payoff Matrix: R(my_action, opponent_action) -> my_reward
    // R(C,C) = -1 (Temptation to defect)
    // R(C,D) = -10 (Sucker's payoff)
    // R(D,C) = 0 (Reward for defecting against a cooperator)
    // R(D,D) = -5 (Punishment for mutual defection)
    private static final double[][] PAYOFFS = {
            {-1, -10}, // My action COOPERATE
            {0, -5}    // My action DEFECT
    };

    /**
     * Constructs an Iterated Prisoner's Dilemma environment with a fixed number of rounds per episode.
     *
     * @param roundsPerEpisode the number of rounds executed before {@code done} becomes {@code true}
     */
    public PrisionersDilemmaEnvironment(int roundsPerEpisode) {
        this.roundsPerEpisode = roundsPerEpisode;
        this.currentRound = 0;
    }


    /**
     * {@inheritDoc}
     *
     * @return {@code 3} ({@link #STATE_START}, {@link #STATE_OPPONENT_COOPERATED},
     *         {@link #STATE_OPPONENT_DEFECTED})
     */
    @Override
    public int getNumStates() {
        return 3;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 2} ({@link #COOPERATE} and {@link #DEFECT})
     */
    @Override
    public int getNumActions() {
        return 2;
    }

    /**
     * Resets the round counter back to {@code 0} for a new episode.
     */
    @Override
    public void reset() {
        this.currentRound = 0;
    }

    /**
     * Plays one simultaneous round for both agents and computes their individual next states
     * and payoffs.
     *
     * @param actions a 2-element array where {@code actions[0]} is agent 1's choice and
     *                {@code actions[1]} is agent 2's choice (each must be {@link #COOPERATE} or
     *                {@link #DEFECT})
     * @return a {@link MultiAgentStepResult} containing each agent's next state (reflecting the
     *         other agent's action), their reward pair, and {@code done = true} once
     *         {@code roundsPerEpisode} rounds have completed
     * @throws IllegalArgumentException if either action is not {@code 0} ({@link #COOPERATE}) or
     *                                  {@code 1} ({@link #DEFECT})
     */
    @Override
    public MultiAgentStepResult step(int[] actions) {
        if (actions[0] < 0 || actions[0] > 1 || actions[1] < 0 || actions[1] > 1) {
            throw new IllegalArgumentException("Actions must be 0 (COOPERATE) or 1 (DEFECT)");
        }
        currentRound++;
        double[] rewards = new double[]{PAYOFFS[actions[0]][actions[1]], PAYOFFS[actions[1]][actions[0]]};
        //double reward1 = PAYOFFS[actions[0]][actions[1]];
        //double reward2 = PAYOFFS[actions[1]][actions[0]];

        int nextState1 = (actions[1] == COOPERATE) ? STATE_OPPONENT_COOPERATED : STATE_OPPONENT_DEFECTED;
        int nextState2 = (actions[0] == COOPERATE) ? STATE_OPPONENT_COOPERATED : STATE_OPPONENT_DEFECTED;

        boolean done = currentRound >= roundsPerEpisode;

        return new MultiAgentStepResult(nextState1, nextState2, rewards, done);
    }
}