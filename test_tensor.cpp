#include "tensor.hpp"
#include <cassert>
#include <iostream>

int main(){
    Tensor<int> tensor({2, 3});

    // Test setting and getting values
    tensor.at({0, 0}) = 1;
    tensor.at({0, 1}) = 2;
    tensor.at({0, 2}) = 3;
    tensor.at({1, 0}) = 4;
    tensor.at({1, 1}) = 5;
    tensor.at({1, 2}) = 6;

    assert(tensor.getShape() == std::vector<size_t>({2, 3}));
    assert(tensor.getStrides() == std::vector<size_t>({3, 1}));
    assert(tensor.getData() == std::vector<int>({1, 2, 3, 4, 5, 6}));
    assert(tensor.at({0, 0}) == 1);
    assert(tensor.at({0, 1}) == 2);
    assert(tensor.at({0, 2}) == 3);
    assert(tensor.at({1, 0}) == 4);
    assert(tensor.at({1, 1}) == 5);
    assert(tensor.at({1, 2}) == 6);

    // Print the tensor
    std::cout << "Tensor contents:" << std::endl;
    tensor.print2D();

    Tensor<float> t({2, 3});
    bool threw = false;
    try {
        tensor.at({1, 2, 5}); // should throw
    } catch (const std::out_of_range&) {
        threw = true;
    }
    assert(threw);
    return 0;
}
