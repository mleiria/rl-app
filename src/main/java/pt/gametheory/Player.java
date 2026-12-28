package pt.gametheory;

/**
 * Represents a participant in an Iterated Prisoner's Dilemma {@link Game}.
 *
 * <p>Each player has an immutable display name, a {@link Strategy} used to select actions
 * each round, and a mutable cumulative score updated by the game engine.</p>
 *
 * @see Game
 * @see Strategy
 */
public class Player {

    private final String name;
    private final Strategy strategy;
    private int score;

    /**
     * Creates a new player with an initial score of {@code 0}.
     *
     * @param name     the display name of the player
     * @param strategy the decision strategy used to choose actions each round
     */
    public Player(String name, Strategy strategy) {
        this.name = name;
        this.strategy = strategy;
        this.score = 0;
    }

    /**
     * Delegates to this player's {@link Strategy} to select an action for the current round.
     *
     * @param opponentLastChoice the opponent's choice in the previous round, or {@code null} on the first round
     * @return the player's chosen action for the current round
     */
    public Choice makeChoice(final Choice opponentLastChoice) {
        return strategy.makeChoice(opponentLastChoice);
    }

    /**
     * Adds the specified number of points to this player's cumulative score.
     *
     * @param points the payoff points to add
     */
    public void addToScore(int points) {
        this.score += points;
    }

    /**
     * Returns this player's display name.
     *
     * @return the player's name
     */
    public String getName() {
        return name;
    }

    /**
     * Returns this player's current cumulative score.
     *
     * @return the accumulated score across all rounds played so far
     */
    public int getScore() {
        return score;
    }
}
