#include "tensor.hpp"
#include <iostream>

int main() {
    Tensor<float> tensor({2, 3});

    tensor.at({1, 2}) = 7.0f;

    // Access and print values
    std::cout << "tensor[0][0] = " << tensor.at({0, 0}) << std::endl;
    std::cout << "tensor[0][1] = " << tensor.at({0, 1}) << std::endl;
    std::cout << "tensor[1][2] = " << tensor.at({1, 2}) << std::endl;

    tensor.print2D();

    return 0;
}