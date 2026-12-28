package pt.rl.drl;

import ai.djl.Model;
import ai.djl.engine.Engine;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.EasyTrain;
import ai.djl.training.GradientCollector;
import ai.djl.training.Trainer;
import ai.djl.training.dataset.ArrayDataset;
import ai.djl.training.dataset.Batch;
import ai.djl.training.listener.TrainingListener;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.translate.NoopTranslator;

import java.util.Random;

/**
 * Standalone Deep Java Library (DJL) binary classification example that predicts mouse survival
 * from synthetic environmental and physiological features.
 *
 * <p>Generates a synthetic dataset of 5-dimensional feature vectors
 * {@code [x, y, hunger, stress, density]} labeled {@code 1} (dead) or {@code 0} (alive) with
 * 5% label-flip noise, trains a 3-layer MLP ({@code 5 -> 32 -> 16 -> 1} logit) using sigmoid
 * binary cross-entropy loss and Adam optimization, and evaluates predictions on two sample inputs.</p>
 */
public class SurvivalClassifierDJL {

    /**
     * Container holding paired feature and label {@link NDArray} tensors for training.
     */
    static class Data {
        /** Feature matrix of shape {@code (N, 5)}: {@code [x, y, hunger, stress, density]}. */
        NDArray features; // shape: (N, 5)
        /** Binary label column vector of shape {@code (N, 1)} ({@code 1 = dead}, {@code 0 = alive}). */
        NDArray labels;   // shape: (N, 1)  (1=dead, 0=alive)

        /**
         * Creates a dataset holder wrapping the given feature and label tensors.
         *
         * @param f feature tensor of shape {@code (N, 5)}
         * @param l label tensor of shape {@code (N, 1)}
         */
        Data(NDArray f, NDArray l) { this.features = f; this.labels = l; }
    }

    /**
     * Synthesizes a reproducible mouse-survival classification dataset.
     *
     * <p>Features are sampled uniformly over {@code x, y in [0, 100)}, {@code hunger, stress in [0, 1)},
     * and {@code density in [0, 50)}. A sample is labeled {@code 1.0} (dead) if
     * {@code (stress > 0.8 && hunger > 0.85)} or {@code density > 45.0}, then independently flipped
     * with 5% probability to simulate measurement noise.</p>
     *
     * @param manager    DJL {@link NDManager} used to allocate the returned {@link NDArray} tensors
     * @param numSamples number of synthetic examples to generate
     * @param seed       PRNG seed for deterministic data generation
     * @return a {@link Data} instance containing the generated feature matrix and label vector
     */
    static Data createFakeSurvivalData(NDManager manager, int numSamples, long seed) {
        Random rng = new Random(seed);

        float[] x = new float[numSamples];
        float[] y = new float[numSamples];
        float[] hunger = new float[numSamples];
        float[] stress = new float[numSamples];
        float[] density = new float[numSamples];
        float[] labels = new float[numSamples];

        for (int i = 0; i < numSamples; i++) {
            x[i] = rng.nextFloat() * 100f;
            y[i] = rng.nextFloat() * 100f;
            hunger[i] = rng.nextFloat();
            stress[i] = rng.nextFloat();
            density[i] = rng.nextFloat() * 50f;

            boolean condition1 = (stress[i] > 0.8f) && (hunger[i] > 0.85f);
            boolean condition2 = (density[i] > 45f);
            float label = (condition1 || condition2) ? 1f : 0f;

            // 5% label flip noise
            boolean flip = rng.nextFloat() < 0.05f;
            labels[i] = Math.abs(label - (flip ? 1f : 0f));
        }

        // Stack into features: [x, y, hunger, stress, density]
        float[] feat = new float[numSamples * 5];
        for (int i = 0; i < numSamples; i++) {
            int base = i * 5;
            feat[base]     = x[i];
            feat[base + 1] = y[i];
            feat[base + 2] = hunger[i];
            feat[base + 3] = stress[i];
            feat[base + 4] = density[i];
        }

        NDArray features = manager.create(feat, new Shape(numSamples, 5));
        NDArray labelArr = manager.create(labels, new Shape(numSamples, 1));

        long alive = labelArr.eq(0).sum().toLongArray()[0];
        long dead  = labelArr.eq(1).sum().toLongArray()[0];
        System.out.println("Generated " + numSamples + " samples.");
        System.out.println("Number of 'alive' mice (0): " + alive);
        System.out.println("Number of 'dead' mice (1): " + dead + "\n");

        return new Data(features, labelArr);
    }

    /**
     * Builds the feed-forward neural network architecture ({@code 32 -> ReLU -> 16 -> ReLU -> 1})
     * outputting a single unnormalized logit for binary cross-entropy loss.
     *
     * @return the configured {@link Block} ready to attach to a DJL {@link Model}
     */
    static Block buildNetwork() {
        return new SequentialBlock()
                .add(Linear.builder().setUnits(32).build())
                .add(Activation::relu)
                .add(Linear.builder().setUnits(16).build())
                .add(Activation::relu)
                .add(Linear.builder().setUnits(1).build()); // output: logit
    }

    /**
     * Runs the full synthetic data generation, 200-epoch training loop, and inference demo on
     * healthy and stressed mouse examples.
     *
     * @param args command-line arguments (unused)
     * @throws Exception if DJL engine initialization, training, or prediction fails
     */
    public static void main(String[] args) throws Exception {
        System.out.println("Using engine: " + Engine.getInstance().getEngineName());

        try (NDManager manager = NDManager.newBaseManager();
             Model model = Model.newInstance("survival-classifier")) {

            // --- Step 1 & 2: Data ---
            int numSamples = 10000;
            int batchSize = 32;
            Data data = createFakeSurvivalData(manager, numSamples, 1234L);

            ArrayDataset dataset = new ArrayDataset.Builder()
                    .setData(data.features)       // X
                    .optLabels(data.labels)       // y (shape Nx1)
                    .setSampling(batchSize, true) // shuffle = true
                    .build();

            // --- Step 3: Model ---
            model.setBlock(buildNetwork());

            // --- Step 4: Train ---
            int epochs = 200;
            float learningRate = 0.005f;

            DefaultTrainingConfig config = new DefaultTrainingConfig(
                    // BCEWithLogitsLoss equivalent (sigmoid + BCE, numerically stable)
                    Loss.sigmoidBinaryCrossEntropyLoss())
                    .optOptimizer(Optimizer.adam()
                            .optLearningRateTracker(Tracker.fixed(learningRate))
                            .build())
                    .addTrainingListeners(TrainingListener.Defaults.logging());

            try (Trainer trainer = model.newTrainer(config)) {
                trainer.initialize(new Shape(1, 5)); // input shape

                System.out.println("Starting training...");
                for (int epoch = 1; epoch <= epochs; epoch++) {
                    double epochLossSum = 0.0;
                    int numBatches = 0;

                    for (Batch batch : trainer.iterateDataset(dataset)) {
                        float batchLoss;

                        // Everything that must track gradients stays inside this scope
                        try (GradientCollector gc = Engine.getInstance().newGradientCollector()) {
                            // Forward
                            NDList preds = trainer.forward(batch.getData());     // uses trainer's ParameterStore
                            NDArray yPred = preds.singletonOrThrow();            // (B, 1)

                            // Labels
                            NDArray yTrue = batch.getLabels().head();            // (B, 1)

                            // Loss (BCE-with-logits)
                            NDArray lossTensor = trainer.getLoss()
                                    .evaluate(new NDList(yTrue), new NDList(yPred));

                            // Backprop through the mean loss (scalar)
                            NDArray meanLoss = lossTensor.mean();
                            gc.backward(meanLoss);

                            batchLoss = meanLoss.getFloat();
                        }

                        // Optimizer step after gradients are collected
                        trainer.step();

                        epochLossSum += batchLoss;
                        numBatches++;

                        batch.close();
                    }

                    double epochLoss = epochLossSum / Math.max(1, numBatches);
                    System.out.printf("Epoch [%d/%d], Loss: %.4f%n", epoch, epochs, epochLoss);
                }
                System.out.println("Training finished.\n");

                // --- Step 5: Prediction ---
                try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator())) {
                    NDArray mouseHealthy = manager.create(new float[]{
                            50f, 50f, 0.1f, 0.1f, 5f
                    }, new Shape(1, 5));
                    NDArray mouseStressed = manager.create(new float[]{
                            25f, 30f, 0.9f, 0.9f, 15f
                    }, new Shape(1, 5));
                    NDList outHealthy  = predictor.predict(new NDList(mouseHealthy));
                    NDList outStressed = predictor.predict(new NDList(mouseStressed));

                    NDArray healthyLogit  = outHealthy.singletonOrThrow();
                    NDArray stressedLogit = outStressed.singletonOrThrow();

                    NDArray healthyProb  = Activation.sigmoid(healthyLogit);   // P(dead)
                    NDArray stressedProb = Activation.sigmoid(stressedLogit);  // P(dead)

                    float hp = healthyProb.toFloatArray()[0];
                    float sp = stressedProb.toFloatArray()[0];

                    String healthyPred  = (hp < 0.5f) ? "Alive" : "Dead";
                    String stressedPred = (sp < 0.5f) ? "Alive" : "Dead";

                    System.out.println("--- Making Predictions on New Data ---");
                    System.out.printf("Healthy Mouse -> Survival Probability: %.4f, Prediction: %s%n", hp, healthyPred);
                    System.out.printf("Stressed Mouse -> Survival Probability: %.4f, Prediction: %s%n", sp, stressedPred);
                }
            }
        }
    }

    /**
     * Metric key holder for optional training-loss accumulator lookups.
     */
    static class Average {
        /** Metric name constant for loss tracking. */
        static final String LOSS = "Loss";
    }
}

