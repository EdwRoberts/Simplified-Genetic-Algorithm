#include "Dataset.h"
#include <iostream>

//param constructor
Dataset::Dataset(const std::string &fileName) {
    //Set Fields
    std::ifstream input(fileName);
    std::getline(input, Fields);
    //Get data from file using string stream, convert to double and store in row, push row to Data
    std::string line;
    std::vector<double> row;
    std::string value;
    int x = 0;
    while (std::getline(input, line)) {
        std::stringstream ss(line);
        for (int i = 0; i < 4; i++) {
            if (std::getline(ss, value, ',')) {
                row.push_back(std::stod(value));
            }
        }
        Data.push_back(row);
        row.clear();
        //Find label, then push encoding for it
        std::string label = line.substr(line.find_last_of(',') + 1);
        if (label == "Iris-setosa") { Labels.push_back({1.0, 0.0, 0.0}); } //Iris-setosa encoding
        if (label == "Iris-versicolor") { Labels.push_back({0.0, 1.0, 0.0}); } //Iris-versicolor
        if (label == "Iris-virginica") { Labels.push_back({0.0, 0.0, 1.0}); } //Iris-virginica
    }
}
