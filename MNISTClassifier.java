import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.deeplearning4j.eval.Evaluation;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;

import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;

public class MNISTClassifier {

    public static void main(String[] args) throws Exception {

        System.out.println("MNIST DIGIT RECOGNITION");
        System.out.println("----------------------");

        // 1. Load MNIST training and testing datasets
        System.out.println("\nLoading MNIST dataset...");

        int batchSize = 64;
        int seed = 123;

        DataSetIterator trainData =
                new MnistDataSetIterator(batchSize, true, seed);

        DataSetIterator testData =
                new MnistDataSetIterator(batchSize, false, seed);

        System.out.println("Dataset loaded successfully!");

        // 2. Build the neural network
        System.out.println("\nBuilding Neural Network...");

        MultiLayerConfiguration configuration =
                new NeuralNetConfiguration.Builder()
                        .seed(seed)
                        .updater(new Adam(0.001))
                        .list()

                        // Input layer: 784 pixels
                        .layer(new DenseLayer.Builder()
                                .nIn(784)
                                .nOut(128)
                                .activation(Activation.RELU)
                                .build())

                        // Hidden layer
                        .layer(new DenseLayer.Builder()
                                .nOut(64)
                                .activation(Activation.RELU)
                                .build())

                        // Output layer: 10 digit classes
                        .layer(new OutputLayer.Builder(
                                LossFunctions.LossFunction.MCXENT)
                                .nOut(10)
                                .activation(Activation.SOFTMAX)
                                .build())

                        .build();

        MultiLayerNetwork model =
                new MultiLayerNetwork(configuration);

        model.init();

        model.setListeners(new ScoreIterationListener(100));

        System.out.println("Neural network created successfully!");

        // 3. Train the neural network
        System.out.println("\nTraining the neural network...");

        int epochs = 3;

        for (int i = 0; i < epochs; i++) {

            trainData.reset();

            System.out.println("Epoch " + (i + 1) + "/" + epochs);

            model.fit(trainData);
        }

        System.out.println("\nTraining completed!");

        // 4. Evaluate the model on test dataset
        System.out.println("\nEvaluating model on test dataset...");

        testData.reset();

        Evaluation evaluation = model.evaluate(testData);

        // 5. Display test accuracy
        double accuracy = evaluation.accuracy() * 100;

        System.out.println("\nMODEL EVALUATION RESULTS");
        System.out.println("------------------------");

        System.out.printf("Test Accuracy: %.2f%%%n", accuracy);

        System.out.println("\nDetailed Evaluation:");
        System.out.println(evaluation.stats());

        System.out.println("\nMNIST digit recognition completed!");
    }
}
