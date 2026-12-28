package pt.rl.drl;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.EasyTrain;
import ai.djl.training.Trainer;
import ai.djl.training.dataset.Batch;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Adam;
import ai.djl.training.tracker.Tracker;
import ai.djl.translate.Batchifier;

import java.util.*;

/**
 * Deep Q-Network (DQN) reinforcement learning agent implemented with Deep Java Library (DJL).
 *
 * <p>Approximates the action-value function {@code Q(s, a)} using a multilayer perceptron
 * ({@code stateSize -> 24 (ReLU) -> 24 (ReLU) -> actionSize}) trained with L2 (MSE) loss and
 * the Adam optimizer ({@code lr = 0.001}). Stabilizes learning via a bounded FIFO experience
 * replay buffer (capacity {@code 2000}) and &epsilon;-greedy exploration decaying from {@code 1.0}
 * toward {@code 0.01} with factor {@code 0.995} per {@link #replay(int)} call.</p>
 *
 * <p>Callers must initialize the underlying trainer parameters before calling {@link #act(NDManager, float[])}
 * or {@link #replay(int)} (see {@link #main(String[])} for usage).</p>
 */
public class DqnAgent {

    private final int stateSize;
    private final int actionSize;

    // Hyperparameters
    private final Deque<Experience> memory = new LinkedList<>();
    private final int memoryCapacity = 2000;
    private final double gamma = 0.95;    // Discount factor
    private double epsilon = 1.0;   // Exploration rate
    private final double epsilonMin = 0.01;
    private final double epsilonDecay = 0.995;
    private final float learningRate = 0.001f;

    private final Model model;
    private final Trainer trainer;

    /**
     * Constructs a new {@code DqnAgent}, builds its Q-network, and configures a DJL {@link Trainer}
     * using L2 loss and Adam optimization.
     *
     * @param stateSize  dimensionality of the input state feature vector
     * @param actionSize number of discrete actions (output layer units)
     */
    public DqnAgent(int stateSize, int actionSize) {
        this.stateSize = stateSize;
        this.actionSize = actionSize;

        // The Deep Neural Network model
        this.model = buildModel();

        // The trainer is responsible for updating the model's parameters
        DefaultTrainingConfig config = new DefaultTrainingConfig(Loss.l2Loss()) // MSE Loss
                .optOptimizer(
                        Adam.builder().optLearningRateTracker(Tracker.fixed(learningRate)).build());
        this.trainer = model.newTrainer(config);
    }

    /**
     * Constructs the feed-forward Q-network architecture: two 24-unit ReLU hidden layers followed
     * by a linear output layer producing one Q-value per action.
     *
     * @return an uninitialized DJL {@link Model} named {@code "dqn"}
     */
    private Model buildModel() {
        Model model = Model.newInstance("dqn");
        SequentialBlock block = new SequentialBlock();
        block.add(Linear.builder().setUnits(24).build());
        block.add(ai.djl.nn.Activation::relu);
        block.add(Linear.builder().setUnits(24).build());
        block.add(ai.djl.nn.Activation::relu);
        block.add(Linear.builder().setUnits(actionSize).build());
        model.setBlock(block);
        return model;
    }

    /**
     * Transition tuple {@code (s, a, r, s', done)} stored in the experience replay buffer.
     */
    private static class Experience {
        float[] state;
        int action;
        float reward;
        float[] nextState;
        boolean done;

        /**
         * Creates an experience tuple representing a single environment transition.
         *
         * @param state     feature vector of the state before the action
         * @param action    index of the action taken
         * @param reward    immediate scalar reward received
         * @param nextState feature vector of the resulting next state
         * @param done      {@code true} if {@code nextState} is terminal
         */
        Experience(float[] state, int action, float reward, float[] nextState, boolean done) {
            this.state = state;
            this.action = action;
            this.reward = reward;
            this.nextState = nextState;
            this.done = done;
        }
    }

    /**
     * Appends a transition tuple to the replay memory, evicting the oldest entry if the buffer
     * has reached its capacity ({@code 2000}).
     *
     * @param state     feature vector of the state prior to the action
     * @param action    index of the executed action
     * @param reward    immediate reward received
     * @param nextState feature vector of the resulting state
     * @param done      {@code true} if the episode terminated on this transition
     */
    public void remember(float[] state, int action, float reward, float[] nextState, boolean done) {
        if (memory.size() >= memoryCapacity) {
            memory.removeFirst();
        }
        memory.add(new Experience(state, action, reward, nextState, done));
    }

    /**
     * Selects an action for the given state using an &epsilon;-greedy policy.
     *
     * <p>With probability {@code epsilon}, chooses a uniformly random action; otherwise performs
     * a forward pass through the Q-network and returns the action with the maximum predicted Q-value.</p>
     *
     * @param manager DJL {@link NDManager} used to allocate the input state tensor
     * @param state   state feature vector of length {@code stateSize}
     * @return the chosen action index in {@code [0, actionSize - 1]}
     */
    public int act(NDManager manager, float[] state) {
        if (new Random().nextDouble() <= epsilon) {
            return new Random().nextInt(actionSize); // Explore
        }

        // Exploit: Use the model to predict the best action
        NDArray stateArray = manager.create(state).reshape(1, stateSize);
        NDList result = trainer.forward(new NDList(stateArray));
        NDArray qValues = result.singletonOrThrow();
        return (int) qValues.argMax().getLong();
    }

    /**
     * Samples a random minibatch from replay memory, computes Bellman target Q-values
     * ({@code r} for terminal transitions, {@code r + gamma * max_{a'} Q(s', a')} otherwise),
     * performs one gradient update step, and decays {@code epsilon}.
     *
     * <p>Does nothing if fewer than {@code batchSize} transitions are currently stored.</p>
     *
     * @param batchSize number of transitions to sample for this training update
     */
    public void replay(int batchSize) {
        if (memory.size() < batchSize) {
            return; // Don't train if memory is not full enough
        }

        List<Experience> minibatch = new LinkedList<>(memory);
        Collections.shuffle(minibatch);
        minibatch = minibatch.subList(0, batchSize);

        try (NDManager manager = NDManager.newBaseManager()) {
            // Convert the batch of experiences to NDArrays
            float[][] states = new float[batchSize][stateSize];
            float[][] nextStates = new float[batchSize][stateSize];
            int[] actions = new int[batchSize];
            float[] rewards = new float[batchSize];
            boolean[] dones = new boolean[batchSize];

            for (int i = 0; i < batchSize; i++) {
                Experience e = minibatch.get(i);
                states[i] = e.state;
                nextStates[i] = e.nextState;
                actions[i] = e.action;
                rewards[i] = e.reward;
                dones[i] = e.done;
            }

            NDArray statesArray = manager.create(states);
            statesArray.reshape(new Shape(batchSize, stateSize));
            NDArray nextStatesArray = manager.create(nextStates);
            nextStatesArray.reshape(new Shape(batchSize, stateSize));

            // The Bellman Equation: target = reward + gamma * max(Q(next_state))
            NDArray futureRewards = trainer.forward(new NDList(nextStatesArray)).singletonOrThrow();
            NDArray maxFutureRewards = futureRewards.max(new int[]{1});

            // Calculate target Q-values
            NDArray targetQValues = trainer.forward(new NDList(statesArray)).singletonOrThrow().duplicate();
            for (int i = 0; i < batchSize; i++) {
                float target = rewards[i];
                if (!dones[i]) {
                    target += gamma * maxFutureRewards.getFloat(i);
                }
                targetQValues.set(new ai.djl.ndarray.index.NDIndex(i, actions[i]), target);
            }

            // Train the model
            NDList data = new NDList(statesArray);
            NDList labels = new NDList(targetQValues);
            Batch batch = new Batch(manager, data, labels, batchSize, Batchifier.STACK, Batchifier.STACK, 0L, 0L);
            EasyTrain.trainBatch(trainer, batch);
            batch.close();
            trainer.step();
        }

        // Decay epsilon to reduce exploration over time
        if (epsilon > epsilonMin) {
            epsilon *= epsilonDecay;
        }
    }

    /**
     * Demonstrates training a {@code DqnAgent} for 500 episodes on a simple 1D 5-cell line world
     * (start at {@code 0}, goal at {@code 4}, actions {@code 0: left} and {@code 1: right}).
     *
     * @param args command-line arguments (unused)
     * @throws Exception if model initialization or training fails
     */
    public static void main(String[] args) throws Exception {
        // Environment parameters
        final int STATE_SIZE = 1;
        final int ACTION_SIZE = 2; // 0: move left, 1: move right
        final int EPISODES = 500;
        final int BATCH_SIZE = 32;

        DqnAgent agent = new DqnAgent(STATE_SIZE, ACTION_SIZE);
        agent.trainer.initialize(new Shape(1, STATE_SIZE)); // Initialize model parameters

        // The simple 1D environment
        int lineSize = 5;
        int goalPosition = 4;

        for (int e = 0; e < EPISODES; e++) {
            // Reset the environment for a new episode
            float[] state = {0f};

            for (int time = 0; time < 50; time++) {
                try (NDManager manager = NDManager.newBaseManager()) {
                    // Agent chooses an action
                    int action = agent.act(manager, state);

                    // Environment reacts to the action
                    float[] nextState = {state[0]};
                    if (action == 0) { // Move left
                        nextState[0] = Math.max(0, state[0] - 1);
                    } else if (action == 1) { // Move right
                        nextState[0] = Math.min(lineSize - 1, state[0] + 1);
                    }

                    // Determine the reward
                    boolean done = nextState[0] == goalPosition;
                    float reward = done ? 10f : -1f;

                    // Agent stores this experience
                    agent.remember(state, action, reward, nextState, done);

                    // Update the state
                    state = nextState;

                    if (done) {
                        System.out.printf("Episode: %d/%d, Score: %d, Epsilon: %.2f%n",
                                e + 1, EPISODES, time + 1, agent.epsilon);
                        break;
                    }
                }
            }
            // Train the agent with experience replay
            agent.replay(BATCH_SIZE);
        }
    }
}
