#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>
#include <ctime>

#include "Classifier.h"
#include "Dataset.h"

//Generate 15 new classifiers by inheriting two weight layers from the 2 of the best top 10
//Classifier objects in Classifier vec by MSE loss score
void crossover(std::vector<Classifier> &vec) {
    std::vector<Classifier> parents = vec;

    if (parents.size() < 2) return;

    for (int k = 0; k < 15; k++) {
        int randInt1 = rand() % 10;
        int randInt2 = rand() % 10;
        while (randInt2 == randInt1) {
            randInt2 = rand() % 10;
        }

        Classifier child;

        // 50-50
        if (rand() % 2 == 0) {
            child.W1 = parents[randInt1].W1;
            child.W2 = parents[randInt2].W2;
        } else {
            child.W1 = parents[randInt2].W1;
            child.W2 = parents[randInt1].W2;
        }

        vec.push_back(child);
    }
}

//Takes vector of Classifiers and cuts it down to the top 10 and adds 5 random classifiers back in
std::vector<Classifier> selection(std::vector<Classifier> &vec) {
    std::vector<Classifier> newVec;

    //Keep top 10
    vec.resize(10);
    for (size_t i = 0; i < vec.size(); ++i) {
        newVec.push_back(vec[i]);
    }

    //Add 5 new default Classifiers
    for (int i = 0; i < 5; ++i) {
        newVec.push_back(Classifier());
    }

    return newVec;
}

//creates 20 copes from original vector then uses RNG to randomly inc or dec the value
//of weights in weight layers by 0.1, then appends to the original vector
void mutate(std::vector<Classifier> &vec) {
    std::vector<Classifier> newVec;

    for (const auto &c : vec) {
        Classifier mutated = c;

        // W1 mutation
        int W1_rows = mutated.W1.size();
        int W1_cols = (W1_rows > 0) ? mutated.W1[0].size() : 0;
        for (int i = 0; i < W1_rows; i++) {
            for (int j = 0; j < W1_cols; j++) {
                int r = rand() % 100;
                if (r < 5) mutated.W1[i][j] += 0.1;
                else if (r >= 5 && r < 10) mutated.W1[i][j] -= 0.1;
            }
        }

        // W2 mutation
        int W2_rows = mutated.W2.size();
        int W2_cols = (W2_rows > 0) ? mutated.W2[0].size() : 0;
        for (int i = 0; i < W2_rows; i++) {
            for (int j = 0; j < W2_cols; j++) {
                int r = rand() % 100;
                if (r < 5) mutated.W2[i][j] += 0.1;
                else if (r >= 5 && r < 10) mutated.W2[i][j] -= 0.1;
            }
        }

        newVec.push_back(mutated);
    }

    vec.insert(vec.end(), newVec.begin(), newVec.end());
}

//Insertion sort each classifier model in a vector by the average score
void insertionSort(std::vector<Classifier> &vec) {
    for (int i = 1; i < vec.size(); i++) {
        Classifier keyClassifier = vec[i];
        int j = i - 1;
        while (j >= 0 && vec[j].AverageLoss > keyClassifier.AverageLoss) {
            vec[j + 1] = vec[j];
            j--;
        }
        vec[j + 1] = keyClassifier;
    }
}

int main() {
    srand(static_cast<unsigned int>(time(0)));
    Dataset data("Iris.csv"); //Create Dataset
    std::cout << data.Fields << std::endl; //Print Fields
    //Printing Data + Label
    for (int i = 0; i < data.Labels.size(); i++) {
        std::cout << "[" << i + 1 << "]" << " ";
        std::cout << data.Data[i][0] << " " << data.Data[i][1] << " " << data.Data[i][2] << " "
                << data.Data[i][3] << " ";
        if (data.Labels[i][0] == 1) { std::cout << "Iris-setosa" << std::endl; } else if (data.Labels[i][1] == 1) {
            std::cout << "Iris-versicolor" << std::endl;
        } else { std::cout << "Iris-virginica" << std::endl; }
    }
    //Total Samples
    std::cout << "Total Samples: " << data.Labels.size() << std::endl;

    //New Dataset Class Object
    Dataset data2("Iris.csv");

    //New Classifier population
    std::vector<Classifier> sampleClassifier;
    sampleClassifier.resize(50);

    //Get average loss scores for each classifier model
    double averageScore = 0;
    for (int i = 0; i < sampleClassifier.size(); i++) {
        for (int j = 0; j < data2.Data.size(); j++) {
            std::vector<double> predict = sampleClassifier[i] << data2.Data[j];
            double score = sampleClassifier[i].Score(predict, data2.Labels[j]);
            averageScore += score;
        }
        averageScore /= data2.Labels.size();
        sampleClassifier[i].AverageLoss = averageScore;
        averageScore = 0;
    }

    //Sort by average loss score
    insertionSort(sampleClassifier);

    //Loop Until average population loss score is below 0.145
     double popAvgScore = 1.0;
    int loopCount = 1;
     while (popAvgScore > 0.145) {
         sampleClassifier = selection(sampleClassifier);
         crossover(sampleClassifier);
         mutate(sampleClassifier);

         //compute avg loss
         double averageScore = 0;
         for (int i = 0; i < sampleClassifier.size(); i++) {
             for (int j = 0; j < data2.Data.size(); j++) {
                 std::vector<double> predict = sampleClassifier[i] << data2.Data[j];
                 double score = sampleClassifier[i].Score(predict, data2.Labels[j]);
                 averageScore += score;
             }
             averageScore /= data2.Labels.size();
             sampleClassifier[i].AverageLoss = averageScore;
             averageScore = 0;
         }
         for (int i = 0; i < sampleClassifier.size(); i++) {
             averageScore += sampleClassifier[i].AverageLoss;
         }
         popAvgScore = averageScore / sampleClassifier.size();
         std::cout << loopCount <<") Population Average Error: " << popAvgScore << std::endl;
         averageScore = 0;
         loopCount++;
         //Resort population before next round
         insertionSort(sampleClassifier);
     }
    //find most accurate model
    double low = 1.0;
    for (int i = 0; i < sampleClassifier.size(); i++) {
        if (sampleClassifier[i].AverageLoss < low) {
            low = sampleClassifier[i].AverageLoss;
        }
    }
    std::cout << "Most Accurate Model: " << low << std::endl;


    return 0;
}
