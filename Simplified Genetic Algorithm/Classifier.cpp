#include "Classifier.h"

//Default Constructor
Classifier::Classifier() {
    //Resize vectors to specified size and set all values to zero
    W1.resize(4, std::vector<double>(12, 0.0));
    W2.resize(12, std::vector<double>(3, 0.0));
    //Randomly populate vectors
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 12; j++) {
            W1[i][j] = rand() / (RAND_MAX + 1.0);
        }
    }
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 3; j++) {
            W2[i][j] = rand() / (RAND_MAX + 1.0);
        }
    }
}
//Activate the sample vector with randomized weights to create prediction
std::vector<double> Classifier::operator<<(std::vector<double> sample) {
    std::vector<double> intermediate = Activate(sample, W1);
    std::vector<double> output = Activate(intermediate, W2);
    return output;
}

double Classifier::Score(std::vector<double> activation, std::vector<double> label) {
    double output = 0.0;
    double N = label.size();
    for (int i = 0; i < N; i++) {
        double difference = label[i] - activation[i]; //diff of label and activation
        output += difference*difference; //diff squared and summed with all other diffs
    }
    return output/N; // 1/N
}
