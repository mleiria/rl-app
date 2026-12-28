package pt.rl.armedbandit;


import java.util.Random;

/**
 * Bernoulli multi-armed bandit implementation of {@link BanditEnvironment}.
 *
 * <p>Each arm {@code i} has a fixed win probability {@code p_i} in {@code [0.0, 1.0]}. Pulling arm
 * {@code i} performs an independent Bernoulli trial returning {@code 1.0} with probability
 * {@code p_i} and {@code 0.0} otherwise.</p>
 *
 * @see BanditEnvironment
 * @see BanditRunner
 */
public class MultiArmedBandit implements BanditEnvironment {
    private final double[] probabilities;
    private final Random random;

    /**
     * Constructs a new {@code MultiArmedBandit} with the given arm win probabilities and a
     * randomly generated PRNG seed.
     *
     * @param probabilities array where element {@code i} is the win probability of arm {@code i},
     *                      each in the inclusive range {@code [0.0, 1.0]}; defensively cloned
     * @throws IllegalArgumentException if {@code probabilities} is {@code null}, empty,
     *                                  or contains any value outside {@code [0.0, 1.0]}
     */
    public MultiArmedBandit(double[] probabilities) {
        this(probabilities, new Random().nextLong());
    }

    /**
     * Constructs a new {@code MultiArmedBandit} with the given arm win probabilities and an
     * explicit PRNG seed for reproducible experiments.
     *
     * @param probabilities array where element {@code i} is the win probability of arm {@code i},
     *                      each in the inclusive range {@code [0.0, 1.0]}; defensively cloned
     * @param seed          the seed used to initialize the internal {@link Random} generator
     * @throws IllegalArgumentException if {@code probabilities} is {@code null}, empty,
     *                                  or contains any value outside {@code [0.0, 1.0]}
     */
    public MultiArmedBandit(double[] probabilities, long seed) {
        if (probabilities == null || probabilities.length == 0) {
            throw new IllegalArgumentException("Probabilities cannot be null or empty.");
        }
        for (double p : probabilities) {
            if (p < 0.0 || p > 1.0) {
                throw new IllegalArgumentException("Probabilities must be between 0.0 and 1.0.");
            }
        }
        this.probabilities = probabilities.clone();
        this.random = new Random(seed);
    }

    /**
     * Returns the number of arms available in this bandit.
     *
     * @return the total number of arms
     */
    @Override
    public int getNumArms() {
        return this.probabilities.length;
    }

    /**
     * Simulates pulling the specified arm by drawing a Bernoulli sample against its win probability.
     *
     * @param armIndex the zero-based index of the arm to pull
     * @return {@code 1.0} if the trial succeeds, or {@code 0.0} otherwise
     * @throws IllegalArgumentException if {@code armIndex < 0} or {@code armIndex >= getNumArms()}
     */
    @Override
    public double pullArm(int armIndex) {
        if (armIndex < 0 || armIndex >= getNumArms()) {
            throw new IllegalArgumentException("Invalid arm index.");
        }
        return random.nextDouble() < this.probabilities[armIndex] ? 1.0 : 0.0;
    }
}