package pt.rl;

import org.junit.jupiter.api.Test;
import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.env.TaxiEnvironment;
import pt.rl.mdp.vo.StepResult;
import pt.runner.MainEvaluator;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and convergence tests for the 10&times;10 {@link TaxiEnvironment}.
 */
public class TaxiEnvironmentTest {

    @Test
    public void gridGeometryAndLandmarksMatch10x10Layout() {
        TaxiEnvironment env = new TaxiEnvironment();
        assertEquals(10, env.getGridRows());
        assertEquals(10, env.getGridCols());
        assertEquals(2000, env.getNumStates());
        assertEquals(6, env.getNumActions());

        Map<Integer, String> special = env.getSpecialStates();
        assertEquals(4, special.size());
        assertEquals("R", special.get(0));   // (0, 0)
        assertEquals("G", special.get(9));   // (0, 9)
        assertEquals("Y", special.get(90));  // (9, 0)
        assertEquals("B", special.get(98));  // (9, 8)
    }

    @Test
    public void stateEncodingIsBijectiveAcrossAll2000States() {
        TaxiEnvironment env = new TaxiEnvironment();
        Set<Integer> seen = new HashSet<>();

        for (int row = 0; row < 10; row++) {
            for (int col = 0; col < 10; col++) {
                for (int pass = 0; pass < 5; pass++) {
                    for (int dest = 0; dest < 4; dest++) {
                        int expected = dest + 4 * pass + 20 * col + 200 * row;
                        assertEquals(expected, TaxiEnvironment.encodeState(row, col, pass, dest));
                        assertEquals(expected, env.setState(row, col, pass, dest));
                        assertTrue(expected >= 0 && expected < 2000);
                        assertTrue(seen.add(expected), "Duplicate encoded state: " + expected);
                    }
                }
            }
        }
        assertEquals(2000, seen.size());
    }

    @Test
    public void resetProducesValidStateWithDistinctPassengerAndDestination() {
        TaxiEnvironment env = new TaxiEnvironment();
        for (int i = 0; i < 200; i++) {
            int state = env.reset();
            assertTrue(state >= 0 && state < 2000);
            assertTrue(env.getTaxiRow() >= 0 && env.getTaxiRow() < 10);
            assertTrue(env.getTaxiCol() >= 0 && env.getTaxiCol() < 10);
            assertTrue(env.getPassengerLocationIdx() >= 0 && env.getPassengerLocationIdx() < 4);
            assertTrue(env.getDestinationIdx() >= 0 && env.getDestinationIdx() < 4);
            assertNotEquals(env.getPassengerLocationIdx(), env.getDestinationIdx());
        }
    }

    @Test
    public void boundariesClampAtEdgesOf10x10Grid() {
        TaxiEnvironment env = new TaxiEnvironment();

        // Top-left corner (0, 0): North (1) and West (3) clamp
        int topLeft = env.setState(0, 0, 2, 1);
        assertEquals(topLeft, env.step(1).nextState());
        assertEquals(topLeft, env.step(3).nextState());
        assertEquals(0, env.getTaxiRow());
        assertEquals(0, env.getTaxiCol());

        // Bottom-right corner (9, 9): South (0) and East (2) clamp
        int bottomRight = env.setState(9, 9, 2, 1);
        assertEquals(bottomRight, env.step(0).nextState());
        assertEquals(bottomRight, env.step(2).nextState());
        assertEquals(9, env.getTaxiRow());
        assertEquals(9, env.getTaxiCol());
    }

    @Test
    public void pickupAndDropoffRulesAndRewardsWorkCorrectly() {
        TaxiEnvironment env = new TaxiEnvironment();

        // Taxi at (5, 5), Passenger at Blue (9, 8), Destination at Red (0, 0)
        int state = env.setState(5, 5, 3, 0);

        // Illegal pickup away from passenger
        StepResult illegalPickup = env.step(4);
        assertEquals(-10.0, illegalPickup.reward());
        assertFalse(illegalPickup.done());
        assertEquals(state, illegalPickup.nextState());

        // Illegal dropoff without passenger
        StepResult illegalDropoff = env.step(5);
        assertEquals(-10.0, illegalDropoff.reward());
        assertFalse(illegalDropoff.done());
        assertEquals(state, illegalDropoff.nextState());

        // Move to Blue (9, 8) and pick up
        env.setState(9, 8, 3, 0);
        StepResult validPickup = env.step(4);
        assertEquals(-1.0, validPickup.reward());
        assertFalse(validPickup.done());
        assertEquals(4, env.getPassengerLocationIdx());

        // Illegal pickup when passenger already in taxi
        StepResult doublePickup = env.step(4);
        assertEquals(-10.0, doublePickup.reward());
        assertFalse(doublePickup.done());

        // Illegal dropoff at wrong landmark
        StepResult wrongDropoff = env.step(5);
        assertEquals(-10.0, wrongDropoff.reward());
        assertFalse(wrongDropoff.done());

        // Move to Red (0, 0) and drop off
        env.setState(0, 0, 4, 0);
        StepResult validDropoff = env.step(5);
        assertEquals(20.0, validDropoff.reward());
        assertTrue(validDropoff.done());
    }

    @Test
    public void invalidStateAndActionThrowIllegalArgumentException() {
        TaxiEnvironment env = new TaxiEnvironment();
        assertThrows(IllegalArgumentException.class, () -> env.setState(-1, 0, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> env.setState(10, 0, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> env.setState(0, 10, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> env.setState(0, 0, 5, 1));
        assertThrows(IllegalArgumentException.class, () -> env.setState(0, 0, 0, 4));
        assertThrows(IllegalArgumentException.class, () -> env.step(-1));
        assertThrows(IllegalArgumentException.class, () -> env.step(6));
    }

    @Test
    public void qLearningConvergesToOptimalPolicyOn10x10Grid() throws InterruptedException {
        TaxiEnvironment env = new TaxiEnvironment();
        Agent qAgent = new QLearningAgent(env.getNumStates(), env.getNumActions());

        MainEvaluator.trainAgent(qAgent, env, 100_000);

        // Benchmark 1: Taxi (5,5) -> Yellow (9,0) [9 moves] + Pickup [1] -> Green (0,9) [18 moves] + Dropoff [1] = 29 steps
        int b1Steps = runGreedyEpisode(env, qAgent.getQTable(), env.setState(5, 5, 2, 1));
        assertEquals(29, b1Steps, "Expected optimal 29-step path for Benchmark 1");

        // Benchmark 2: Taxi (0,1) -> Red (0,0) [1 move] + Pickup [1] -> Green (0,9) [9 moves] + Dropoff [1] = 12 steps
        int b2Steps = runGreedyEpisode(env, qAgent.getQTable(), env.setState(0, 1, 0, 1));
        assertEquals(12, b2Steps, "Expected optimal 12-step path for Benchmark 2");
    }

    private static int runGreedyEpisode(TaxiEnvironment env, double[][] qTable, int state) {
        boolean done = false;
        int steps = 0;
        while (!done && steps < 200) {
            int action = MainEvaluator.getBestAction(qTable, state);
            StepResult result = env.step(action);
            state = result.nextState();
            done = result.done();
            steps++;
        }
        assertTrue(done, "Greedy policy failed to complete episode within 200 steps");
        return steps;
    }
}
