```java
package org.braintrust;

import java.util.Arrays;

public class AssignmentQ4 {

  public static double[][] dataTesting = {...};
  public static double[][] dataTraining = {...};
  public static double[][] dataUnknown = {...};

  public static void main(String[] args) {

    int OUTPUT_NEURONS = 3;
    int INPUT_NEURONS = 13;
    int[] TOPOLOGY = new int[] {INPUT_NEURONS, 20, OUTPUT_NEURONS};
    double LEARNING_RATE = 0.7;
    int EPOCHS = 100;
    int TRIALS = 50;

    // Normalize data
    double[] max = new double[INPUT_NEURONS + 1];
    for (double[] datum : dataTraining) {
      for (int i = 1; i < datum.length; i++) {
        max[i] = Math.max(max[i], datum[i]);
      }
    }
    for (double[] datum : dataTesting) {
      for (int i = 1; i < datum.length; i++) {
        max[i] = Math.max(max[i], datum[i]);
      }
    }
    for (double[] datum : dataUnknown) {
      for (int i = 1; i < datum.length; i++) {
        max[i] = Math.max(max[i], datum[i]);
      }
    }
    for (double[] datum : dataTraining) {
      for (int i = 1; i < datum.length; i++) {
        datum[i] /= max[i];
      }
    }
    for (double[] datum : dataTesting) {
      for (int i = 1; i < datum.length; i++) {
        datum[i] /= max[i];
      }
    }
    for (double[] datum : dataUnknown) {
      for (int i = 1; i < datum.length; i++) {
        datum[i] /= max[i];
      }
    }


    int errorErrors = 0;
    int errorTotal = 0;

    for (int j = 0; j < TRIALS; j++) {

      // Create network
      NeuralNetwork n = new NeuralNetwork(LEARNING_RATE, TOPOLOGY);

      // Train network
      for (int i = 0; i < EPOCHS; i++) {
        for (double[] datum : dataTraining) {
          double[] input = Arrays.copyOfRange(datum, 1, datum.length);
          assert(input.length == INPUT_NEURONS);
          int classTarget = (int) Math.round(datum[0]);
          double[] outputTarget = new double[3];
          outputTarget[classTarget - 1] = 1;

          n.train(input, outputTarget);
        }
      }

      // Test Network
      for (double[] datum : dataTesting) {
        double[] input = Arrays.copyOfRange(datum, 1, datum.length);
        int classTarget = (int) Math.round(datum[0]);
        double[] outputTarget = new double[3];
        outputTarget[classTarget - 1] = 1;

        double[] outputActual = n.classify(input);
        int classActual = Utilities.maxIndex(outputActual) + 1;

        errorTotal++;
        if (classActual == classTarget) {
          System.out.println("CORRECT " + classActual);
        } else {
          System.out.println("INCORRECT " + classActual + " vs " + classTarget);
          errorErrors++;
        }

      }

      System.out.println("\n");

      // Analyze unknown data
      for (double[] datum : dataUnknown) {
        double[] input = Arrays.copyOfRange(datum, 1, datum.length);

        double[] outputActual = n.classify(input);
        int classActual = Utilities.maxIndex(outputActual) + 1;

        System.out.println("UNKNOWN " + classActual);

      }


      System.out.println("\n\nERROR RATE " + errorErrors / (double) errorTotal);
    }
  }
}

package org.braintrust;

import java.util.Collections;
import java.util.ArrayList;

public class NeuralNetwork {

  final double learningRate;

  // Create a new NeuralNetwork with some number of layers, all
  // weights randomly initialized.
  public NeuralNetwork(double learningRate, int[] topology) {
    this.learningRate = learningRate;
    int layerCount = topology.length;
    this.weights = new ArrayList<double[][]>();

    // Iterating over layers, skipping the input layer
    for (int i = 0; i < layerCount - 1; i++) {
      int previousLayerNeuronCount = topology[i];
      int layerNeuronCount = topology[i + 1];

      // This effectively sets index i
      double[][] layerWeights = new double[layerNeuronCount][previousLayerNeuronCount];

      // Iterating over nodes in this layer
      for (int j = 0; j < layerNeuronCount; j++) {
        for (int k = 0; k < previousLayerNeuronCount; k++) {
          layerWeights[j][k] = Math.random() * 2 - 1;
        }
      }

      this.weights.add(layerWeights);
    }
  }

  public NeuralNetwork(double learningRate, ArrayList<double[][]> weights) {
    this.learningRate = learningRate;
    this.weights = weights;
    assert(this.weights.size() >= 2);
  }

  // Returns the error after updating weights
  public void train(double[] inputs, double[] outputsTarget) {
    assert(outputsTarget.length == weights.get(weights.size() - 1).length);
    
    ArrayList<double[]> layersOutputs = new ArrayList<double[]>();    
    classify(inputs, layersOutputs);

    // Calculate sensitivities for the output nodes
    int outputNeuronCount = this.weights.get(this.weights.size() - 1).length;
    double[] nextLayerSensitivities = new double[outputNeuronCount];
    assert(layersOutputs.get(layersOutputs.size() - 1).length == outputNeuronCount);
    for (int i = 0; i < outputNeuronCount; i++) {
      nextLayerSensitivities[i] = calculateErrorPartialDerivitive(
        layersOutputs.get(layersOutputs.size() - 1)[i],
        outputsTarget[i]
      ) * calculateActivationDerivitive(layersOutputs.get(layersOutputs.size() - 1)[i]);
      assert(!Double.isNaN(nextLayerSensitivities[i]));
    }

    for (int weightsIndex = this.weights.size() - 1; weightsIndex >= 0; weightsIndex--) {
      int previousLayerNeuronCount = this.weights.get(weightsIndex)[0].length;
      int nextLayerNeuronCount = this.weights.get(weightsIndex).length;
      assert(nextLayerSensitivities.length == nextLayerNeuronCount);

      double[] previousLayerOutputs = layersOutputs.get(weightsIndex);
      double[] previousLayerSensitivities = new double[previousLayerNeuronCount];

      // Iterate over neurons in the previous layer
      for (int j = 0; j < previousLayerNeuronCount; j++) {

        // Calculate the sensitivity of this node
        double sensitivity = 0;
        for (int i = 0; i < nextLayerNeuronCount; i++) {
          sensitivity += nextLayerSensitivities[i] * this.weights.get(weightsIndex)[i][j];
        }
        sensitivity *= calculateActivationDerivitive(previousLayerOutputs[j]);
        assert(!Double.isNaN(sensitivity));
        previousLayerSensitivities[j] = sensitivity;

        for (int i = 0; i < nextLayerNeuronCount; i++) {
          double weightDelta = learningRate * nextLayerSensitivities[i] * calculateActivation(previousLayerOutputs[j]);
          this.weights.get(weightsIndex)[i][j] += weightDelta;
          assert(!Double.isNaN(this.weights.get(weightsIndex)[i][j]) && !Double.isInfinite(this.weights.get(weightsIndex)[i][j]));
        }
      }

      nextLayerSensitivities = previousLayerSensitivities;
    }
  }

  public double[] classify(double[] inputs) {
    ArrayList<double[]> layersOutputsUnactivated = new ArrayList<double[]>();
    return classify(inputs, layersOutputsUnactivated);
  }

  public double[] classify(double[] inputs, ArrayList<double[]> layersOutputsUnactivated) {
    assert(layersOutputsUnactivated.isEmpty());
    assert(inputs.length == this.weights.get(0)[0].length);

    layersOutputsUnactivated.add(inputs);

    int layerCount = this.weights.size();

    for (int i = 0; i < layerCount; i++) {
      int neuronCount = this.weights.get(i).length;
      int lengthInputs = inputs.length;
      int lengthOutputs = this.weights.get(i).length;

      double[] outputsUnactivated = new double[lengthOutputs];
      double[] outputs = new double[lengthOutputs];

      // Iterating over each neuron in layer
      for (int j = 0; j < neuronCount; j++) {
        assert(lengthInputs == this.weights.get(i)[j].length);

        // Iterating over each input value
        double output = 0;
        for (int k = 0; k < inputs.length; k++) {
          output += inputs[k] * this.weights.get(i)[j][k];
        }
        assert(!Double.isNaN(output));
        outputsUnactivated[j] = output;
        outputs[j] = calculateActivation(output);
      }

      layersOutputsUnactivated.add(outputsUnactivated);
      inputs = outputs;
    }

    return layersOutputsUnactivated.get(layersOutputsUnactivated.size() - 1);
  }

  // (layers) * (nodes in layer) * (nodes in previous layer)
  private ArrayList<double[][]> weights;

  private double calculateActivation(double input) {
    return 1 / (1 + Math.exp(-input));
  }

  private double calculateActivationDerivitive(double input) {
    return Math.exp(input) / Math.pow(1 + Math.exp(input), 2);
  }

  private double calculateErrorPartialDerivitive(double actual, double target) {
    return Utilities.calculateErrorPartialDerivitive(actual, target);
  }

  // Uses sum of squares, but other formulas are possible
  private double calculateError(double[] outputsActual, double[] outputsTarget) {
    return Utilities.calculateError(outputsActual, outputsTarget);
  }

}
```