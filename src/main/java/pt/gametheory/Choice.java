package pt.gametheory;

/**
 * Possible actions a player can take in a single round of the Iterated Prisoner's Dilemma.
 *
 * @see Strategy
 * @see Game
 */
public enum Choice {

    /**
     * Cooperate with the opponent, aiming for mutual benefit.
     */
    COOPERATE,

    /**
     * Defect against the opponent to seek a higher individual payoff or avoid exploitation.
     */
    DEFECT
}
