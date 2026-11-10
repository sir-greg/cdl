#include <stdio.h>
#include <tensor.h>
#include <dataset.h>
#include <stdlib.h>

const char* mnist_train_labels = "./dataset/mnist/train-labels";
const char* mnist_train_samples = "./dataset/mnist/train-labels";

const char* mnist_test_labels = "./dataset/mnist/train-labels";
const char* mnist_test_samples = "./dataset/mnist/train-labels";

typedef struct MnistDataset {
    Dataset dataset;
    Tensor* X;
    Tensor* y;
} MnistDataset;

void ParseIDX(char* char_data, Tensor* tensors) {
    
}

void InitMnistDataset(MnistDataset* dataset, const char* root_labels, const char* root_samples) {
    FILE* flabels, *fsamples;
    flabels = fopen(root_labels, "r");
    fsamples = fopen(root_samples, "r");

    fseek(flabels, 0L, SEEK_END);
    size_t labels_sz = ftell(flabels); 
    fseek(flabels, 0L, SEEK_SET);

    fseek(fsamples, 0L, SEEK_END);
    size_t samples_sz = ftell(fsamples); 
    fseek(fsamples, 0L, SEEK_SET);

    char* labels_unparsed = malloc(labels_sz);
    char* samples_unparsed = malloc(samples_sz);

    fread(labels_unparsed, 1, labels_sz, flabels);
    fread(samples_unparsed, 1, samples_sz, fsamples);

    Tensor* labels = NULL;
    Tensor* samples = NULL;

    ParseIDX(labels, labels_data);
    ParseIDX(samples, samples_data);
}

int main() {
    MnistDataset train_dataset;
    MnistDataset test_dataset;
    InitMnistDataset(&train_dataset, root_path);
    InitMnistDataset(MnistDataset *dataset, const char *root_path)
}
